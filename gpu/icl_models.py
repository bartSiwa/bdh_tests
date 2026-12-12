"""Models for in-context learning on Omniglot episodes.

All sequence models share the same image encoder (Conv-4, the standard few-shot backbone) and the same token layout:
each image -> one token (encoder + linear to D), each label -> one token (embedding of 20 labels).
The sequence core is either BDH (bdh.py maths, gpu/lm_models.BDHCode) or GPT-2 with RoPE (same parameter count).
A prediction (20 labels) is read at every image position.

proto: Prototypical Network with the same encoder (no sequence model): the query is classified by the nearest class
mean of the context drawings. A reference for what a good feature extractor alone achieves.
"""
import math
from contextlib import nullcontext
import os
import sys

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_models import BDHCode, bdh  # noqa: E402  (lm_models puts the repo root on the path)

NLAB = 20


class Conv4(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        layers, c = [], 1
        for _ in range(4):
            layers += [nn.Conv2d(c, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(), nn.MaxPool2d(2)]
            c = ch
        self.net = nn.Sequential(*layers)  # 28 -> 14 -> 7 -> 3 -> 1
        self.out = ch

    def forward(self, x):  # (M, 28, 28) -> (M, 64)
        return self.net(x.unsqueeze(1)).flatten(1)


def rope(x, pos, theta=10000.0):
    """rotary position embedding on the last dim (pairs of neighbouring features), x: (B, H, T, hd)"""
    hd = x.size(-1)
    f = 1.0 / theta ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd)
    ang = pos[:, None].float() * f[None]  # (T, hd/2)
    c, s = ang.cos().repeat_interleave(2, -1), ang.sin().repeat_interleave(2, -1)
    xr = torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2)
    return x * c + xr * s


class RoPEBlock(nn.Module):
    def __init__(self, d, nh, dropout):
        super().__init__()
        self.nh = nh
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.drop, self.dropout = nn.Dropout(dropout), dropout
        self.ablate = False

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, 2)
        q, k, v = (t.view(B, T, self.nh, D // self.nh).transpose(1, 2) for t in (q, k, v))
        pos = torch.arange(T, device=x.device)
        q, k = rope(q, pos), rope(k, pos)
        if self.ablate:  # ablation: each position attends only to itself (no information from the context)
            y = v
        else:
            with sdpa_kernel(SDPBackend.MATH) if torch.are_deterministic_algorithms_enabled() else nullcontext():
                # the fused (memory-efficient) attention backward is not deterministic on CUDA
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                   dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.fc2(F.gelu(self.fc(self.ln2(x)))))


class GPT2RoPE(nn.Module):
    """GPT-2 block stack (pre-LayerNorm, softmax causal attention, 4x GELU MLP) with RoPE instead of learned positions."""

    def __init__(self, n_layer=8, d=128, nh=4, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(RoPEBlock(d, nh, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        for n, p in self.named_parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer) if n.endswith(("proj.weight", "fc2.weight")) else 0.02)
            elif n.endswith("bias"):
                nn.init.zeros_(p)

    def set_ablate(self, on):
        for b in self.blocks:
            b.ablate = on

    def forward_embeds(self, e):
        x = e
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x)


class ICLModel(nn.Module):
    def __init__(self, core="bdh", d=128, dropout=0.0, layout="pair"):
        super().__init__()
        self.layout = layout
        self.enc = Conv4()
        # centre the image features before they become tokens: Conv-4 features (after ReLU) share a large common
        # component (cosine ~0.85 between different characters), which makes dot-product attention nearly uniform
        self.feat_bn = nn.BatchNorm1d(self.enc.out)
        self.img_proj = nn.Linear(self.enc.out, d)
        self.lab_emb = nn.Embedding(NLAB, d)
        nn.init.normal_(self.lab_emb.weight, std=0.02)
        if core == "bdh":  # ~1.57M parameters in the core, as the text models (size xs)
            self.core = BDHCode(bdh.BDHConfig(n_layer=6, n_embd=d, n_head=4, mlp_internal_dim_multiplier=32,
                                              dropout=dropout, vocab_size=NLAB))
            self.core.embed = None   # unused parts of the language model
            self.core.lm_head = None
        else:  # ~1.58M
            self.core = GPT2RoPE(n_layer=8, d=d, nh=4, dropout=dropout)
        self.head = nn.Linear(d, NLAB)
        self.kind = core
        # every input token normalised to the same scale (parameter-free LayerNorm, as BDH does at its input anyway):
        # without it an image token was ~36x larger than a label token and GPT-2 could hardly read copied labels
        self.in_ln = nn.LayerNorm(d, elementwise_affine=False, bias=False)

    def set_ablate(self, on):
        if self.kind == "bdh":
            self.core.ablate_memory = on
        else:
            self.core.set_ablate(on)

    def forward(self, imgs, lab, nq=1):
        """imgs (B, T, 28, 28), lab (B, T); the last nq items are queries (their labels are ignored).
        layout 'pair':  tokens img, lab, img, lab, ..., query img           -> logits (B, T, 20) at image positions
        layout 'fused': one token per context example (image + label), then nq query images (no label)
                        -> logits (B, T, 20), one per item (only the queries are meaningful)"""
        B, T = lab.shape
        fi = self.img_proj(self.feat_bn(self.enc(imgs.flatten(0, 1)))).view(B, T, -1)
        if self.layout == "fused":
            ctx = fi[:, :T - nq] + self.lab_emb(lab[:, :T - nq])
            h = self.core.forward_embeds(self.in_ln(torch.cat([ctx, fi[:, T - nq:]], 1)))
            return self.head(h)
        fl = self.lab_emb(lab[:, :-1])
        seq = torch.stack([fi[:, :-1], fl], 2).flatten(1, 2)          # img, lab, img, lab, ...
        seq = torch.cat([seq, fi[:, -1:]], 1)                        # ..., query img   -> length 2T-1
        h = self.core.forward_embeds(self.in_ln(seq))
        return self.head(h[:, 0::2])                                  # predictions at image positions (B, T, 20)


class ProtoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Conv4()
        self.kind = "proto"

    def set_ablate(self, on):
        pass

    def forward(self, imgs, lab, nq=1):
        """logits (B, T, 20) at the query only (other positions get zeros); distances to class means of the context"""
        B, T = lab.shape
        f = self.enc(imgs.flatten(0, 1)).view(B, T, -1)
        ctx, lc = f[:, :-1], lab[:, :-1]
        onehot = F.one_hot(lc, NLAB).float()                          # (B, T-1, 20)
        cnt = onehot.sum(1)                                           # (B, 20)
        proto = onehot.transpose(1, 2) @ ctx / cnt.clamp(min=1)[..., None]
        d2 = ((f[:, -1:, :] - proto) ** 2).sum(-1)                    # (B, 1->20)
        logits = torch.where(cnt > 0, -d2, torch.full_like(d2, -1e9))
        out = torch.zeros(B, T, NLAB, device=imgs.device)
        out[:, -1] = logits
        return out


def make(kind, dropout=0.0, layout="pair"):
    return ProtoNet() if kind == "proto" else ICLModel(kind, dropout=dropout, layout=layout)


if __name__ == "__main__":
    for k in ("bdh", "gpt2", "proto"):
        m = make(k)
        core = sum(p.numel() for p in m.core.parameters()) if hasattr(m, "core") else 0
        print(k, f"total {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M, core {core / 1e6:.2f}M")
