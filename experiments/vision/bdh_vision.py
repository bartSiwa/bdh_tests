"""BDH-GPU adapted to images ("BDH-Vision"), plus a param-matched ViT baseline.

Changes w.r.t. bdh.py (language model), everything else is kept as in the repo:
  * input:     image -> P x P patches -> Linear(P*P*C, D)        (instead of byte embedding)
  * position:  2D RoPE in neuron space: half of each head's N neurons rotate with the
               patch row, the other half with the patch column      (instead of 1D RoPE over time)
  * attention: bidirectional by default. Because BDH attention is linear, it is computed in
               its *state* form: rho = sum_patches k v^T  (N x D per head), then every patch
               reads a = q rho.  Cost O(T*N*D) instead of O(T^2*N).
               mode="causal" keeps the original strictly-causal raster-order read (tril(-1)).
  * readout:   mean over patches -> LayerNorm -> Linear(D, classes)
Kept: one shared (E, Dx, Dy) for all layers, ReLU -> positive sparse neurons, x*y gating,
parameter-free LayerNorm, the residual update x = LN(x + LN(y_mlp)).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def patchify(img, p):
    B, C, H, W = img.shape
    x = img.unfold(2, p, p).unfold(3, p, p)  # B C H/p W/p p p
    return x.permute(0, 2, 3, 1, 4, 5).reshape(B, (H // p) * (W // p), C * p * p)


def rope(phases, v):
    """Same rotation as bdh.Attention.rope (pairs of neighbouring neurons)."""
    v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
    ph = (phases % 1) * (2 * math.pi)
    return v * torch.cos(ph).to(v.dtype) + v_rot * torch.sin(ph).to(v.dtype)


class BDHVision(nn.Module):
    def __init__(self, img=28, ch=1, patch=4, n_classes=10, n_layer=4, n_embd=128,
                 n_head=4, mlp_internal_dim_multiplier=16, dropout=0.1, mode="bidirectional"):
        super().__init__()
        assert mode in ("bidirectional", "causal")
        self.mode, self.patch = mode, patch
        self.L, self.nh, D = n_layer, n_head, n_embd
        N = mlp_internal_dim_multiplier * D // n_head
        self.N = N
        g = img // patch
        self.patch_embed = nn.Linear(ch * patch * patch, D)
        # --- the BDH core (same shapes / init as bdh.py) ---
        self.encoder = nn.Parameter(torch.zeros((n_head, D, N)).normal_(std=0.02))  # E  (D->n)
        self.encoder_v = nn.Parameter(torch.zeros((n_head, D, N)).normal_(std=0.02))  # Dy
        self.decoder = nn.Parameter(torch.zeros((n_head * N, D)).normal_(std=0.02))  # Dx
        self.ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(D, n_classes)
        # --- 2D RoPE phases, (T, N): first half of neurons <- row, second half <- column ---
        half = N // 2
        q = (torch.arange(half) / 2).floor() * 2  # quantized like bdh.get_freqs
        freqs = 1.0 / (64.0 ** (q / half)) / (2 * math.pi)
        rows = torch.arange(g).repeat_interleave(g).float()
        cols = torch.arange(g).repeat(g).float()
        ph = torch.cat([rows[:, None] * freqs, cols[:, None] * freqs], dim=1)
        self.register_buffer("phases", ph.view(1, 1, g * g, N))

    def attention(self, xs, v):
        """xs: (B, nh, T, N) positive sparse keys = queries; v: (B, 1, T, D) values."""
        qr = rope(self.phases, xs)
        if self.mode == "causal":
            return (qr @ qr.mT).tril(diagonal=-1) @ v
        rho = qr.mT @ v  # (B, nh, N, D): Hebbian synaptic state of the whole image
        return qr @ rho

    def forward(self, img, targets=None, return_stats=False):
        B = img.size(0)
        x = self.ln(self.patch_embed(patchify(img, self.patch))).unsqueeze(1)  # B,1,T,D
        T = x.size(2)
        stats = []
        for _ in range(self.L):
            x_sparse = F.relu(x @ self.encoder)  # B,nh,T,N
            a = self.ln(self.attention(x_sparse, x))
            y_sparse = F.relu(a @ self.encoder_v)
            xy = self.drop(x_sparse * y_sparse)
            if return_stats:
                stats.append(((x_sparse > 0).float().mean().item(),
                              (y_sparse > 0).float().mean().item(),
                              (xy > 0).float().mean().item()))
            y = self.ln(xy.transpose(1, 2).reshape(B, 1, T, self.nh * self.N) @ self.decoder)
            x = self.ln(x + y)
        logits = self.head(self.ln(x.squeeze(1).mean(1)))
        loss = F.cross_entropy(logits, targets) if targets is not None else None
        return (logits, loss, stats) if return_stats else (logits, loss)


class ViTBlock(nn.Module):
    def __init__(self, d, nh, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nh, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class ViT(nn.Module):
    """Standard ViT: CLS token, learned positions, softmax attention, separate weights per layer."""

    def __init__(self, img=28, ch=1, patch=4, n_classes=10, n_layer=4, d=128, nh=4, dropout=0.1):
        super().__init__()
        self.patch = patch
        T = (img // patch) ** 2
        self.patch_embed = nn.Linear(ch * patch * patch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, T + 1, d).normal_(std=0.02))
        self.blocks = nn.ModuleList(ViTBlock(d, nh, dropout) for _ in range(n_layer))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, img, targets=None):
        x = self.patch_embed(patchify(img, self.patch))
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln(x[:, 0]))
        loss = F.cross_entropy(logits, targets) if targets is not None else None
        return logits, loss
