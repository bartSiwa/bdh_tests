"""Language models for the GPU runs.

BDHCode  - bdh.py from the Pathway repo, same parameters and maths; forward is re-written layer by layer
           only so that each layer can be activation-checkpointed (needed for n = 16k-50k neurons).
           tests/test_models.py checks that it gives the same logits as bdh.BDH.
BDHEq8   - the paper's Eq. (8): residual in neuron space, x_l = x_{l-1} + (D_x v*_{l-1})^+, v*_l = LN(E y_l).
GPT2     - nanoGPT-style baseline (experiments/models.py).

Size presets are roughly parameter-matched between BDH and GPT-2 (see PRESETS / `python lm_models.py`).
"""
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
import bdh  # noqa: E402
import models as base_models  # noqa: E402

# name: (bdh: n_layer, n_embd, n_head, mult) , (gpt2: n_layer, d, nh)
PRESETS = {
    "xs": ((6, 128, 4, 32), (8, 128, 4)),     # ~1.6M  (the CPU runs)
    "s": ((6, 256, 4, 64), (6, 416, 8)),      # ~12.6M
    "m": ((6, 256, 4, 128), (8, 512, 8)),     # ~25M   (bdh.py default config)
    "l": ((8, 384, 4, 128), (12, 624, 8)),    # ~57M
}


FP32_ATTENTION = True  # BDH attention has no softmax: sums grow with length and can exceed fp16's 65504


def attention(attn, xs, v):
    """bdh.Attention, computed in fp32 under mixed precision (same maths; only the number format differs)."""
    dt = xs.device.type
    if FP32_ATTENTION and torch.is_autocast_enabled(dt):
        with torch.autocast(dt, enabled=False):
            q = xs.float()
            return attn(Q=q, K=q, V=v.float())
    return attn(Q=xs, K=xs, V=v)


def _stat(model, x, y, xy):
    if model.stats is not None:
        model.stats.append({"x_active": (x > 0).float().mean().item(), "y_active": (y > 0).float().mean().item(),
                            "xy_active": (xy > 0).float().mean().item(),
                            "x_norm": x.float().norm(dim=-1).mean().item()})


class BDHCode(bdh.BDH):
    use_ckpt = False
    stats = None  # set to [] to collect per-layer sparsity stats (eval only)
    ablate_memory = False  # True: the read from the synapses rho returns zeros (ablation of in-context memory)

    def _layer(self, x, B, T):
        C = self.config
        nh, N = C.n_head, C.n_embd * C.mlp_internal_dim_multiplier // C.n_head
        x_sparse = F.relu(x @ self.encoder)
        a = self.ln(torch.zeros_like(x).expand(B, C.n_head, T, C.n_embd) if self.ablate_memory
                    else attention(self.attn, x_sparse, x))
        y_sparse = F.relu(a @ self.encoder_v)
        xy = x_sparse * y_sparse
        _stat(self, x_sparse, y_sparse, xy)
        xy = self.drop(xy)
        y = self.ln(xy.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder)
        return self.ln(x + y)

    def forward_embeds(self, e):
        """The BDH layers on given input vectors e (B, T, D) instead of byte embeddings; returns (B, T, D)."""
        B, T, _ = e.size()
        x = self.ln(e.unsqueeze(1))
        for _ in range(self.config.n_layer):
            if self.use_ckpt and self.training:
                x = checkpoint(self._layer, x, B, T, use_reentrant=False)
            else:
                x = self._layer(x, B, T)
        return x.view(B, T, self.config.n_embd)

    def forward(self, idx, targets=None):
        x = self.forward_embeds(self.embed(idx))
        logits = x @ self.lm_head
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


class BDHEq8(bdh.BDH):
    use_ckpt = False
    stats = None

    def _layer(self, v, x, B, T):
        C = self.config
        nh, N = C.n_head, C.n_embd * C.mlp_internal_dim_multiplier // C.n_head
        inc = F.relu(v @ self.encoder)
        x = inc if x is None else x + inc
        a = self.ln(attention(self.attn, x, v))
        y_sparse = F.relu(a @ self.encoder_v)
        y = y_sparse * x
        _stat(self, x, y_sparse, y)
        y = self.drop(y)
        v = self.ln(y.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder)
        return v, x

    def forward(self, idx, targets=None):
        B, T = idx.size()
        v = self.ln(self.embed(idx)).unsqueeze(1)
        x = None
        for _ in range(self.config.n_layer):
            if self.use_ckpt and self.training and x is not None:
                v, x = checkpoint(self._layer, v, x, B, T, use_reentrant=False)
            else:
                v, x = self._layer(v, x, B, T)
        logits = v.view(B, T, self.config.n_embd) @ self.lm_head
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def make_lm(name, size, block, dropout=0.1, vocab=256):
    (bl, bd, bh, bm), (gl, gd, gh) = PRESETS[size]
    if name in ("bdh", "bdh_eq8"):
        cfg = bdh.BDHConfig(n_layer=bl, n_embd=bd, n_head=bh, mlp_internal_dim_multiplier=bm,
                            dropout=dropout, vocab_size=vocab)
        return (BDHCode if name == "bdh" else BDHEq8)(cfg)
    if name == "gpt2":
        return base_models.GPT2(n_layer=gl, d=gd, nh=gh, block_size=block, vocab=vocab, dropout=dropout)
    raise ValueError(name)


if __name__ == "__main__":
    for s in PRESETS:
        print(s, {m: f"{sum(p.numel() for p in make_lm(m, s, 512).parameters()) / 1e6:.2f}M"
                  for m in ("bdh", "gpt2")})
