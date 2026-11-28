"""BDH-Vision and ViT for the GPU runs (from experiments/vision/bdh_vision.py).

BDHVisionCk is BDHVision with the same maths, re-written layer by layer so that each layer can be
activation-checkpointed and per-layer sparsity collected (tests/test_models.py checks equality).
Size presets are parameter-matched (`python gpu/vision_models.py`).
"""
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments", "vision"))
from bdh_vision import BDHVision, ViT, patchify  # noqa: E402

# name: (bdh: n_layer, n_embd, n_head, mult), (vit: n_layer, d, nh)
PRESETS = {
    "xs": ((4, 128, 4, 16), (4, 128, 4)),     # ~0.8M (the CPU runs)
    "s": ((6, 192, 4, 24), (6, 192, 3)),      # ~2.7M (ViT-Tiny width, half depth)
    "m": ((8, 384, 4, 48), (12, 384, 6)),     # ~21M  (ViT-S)
}


class BDHVisionCk(BDHVision):
    fp32_attention = True  # see lm_models.FP32_ATTENTION

    def attention(self, xs, v):
        dt = xs.device.type
        if self.fp32_attention and torch.is_autocast_enabled(dt):
            with torch.autocast(dt, enabled=False):
                return super().attention(xs.float(), v.float())
        return super().attention(xs, v)

    use_ckpt = False
    stats = None

    def _layer(self, x, B, T):
        x_sparse = F.relu(x @ self.encoder)
        a = self.ln(self.attention(x_sparse, x))
        y_sparse = F.relu(a @ self.encoder_v)
        xy = x_sparse * y_sparse
        if self.stats is not None:
            self.stats.append({"x_active": (x_sparse > 0).float().mean().item(),
                               "y_active": (y_sparse > 0).float().mean().item(),
                               "xy_active": (xy > 0).float().mean().item()})
        xy = self.drop(xy)
        y = self.ln(xy.transpose(1, 2).reshape(B, 1, T, self.nh * self.N) @ self.decoder)
        return self.ln(x + y)

    def forward(self, img, targets=None, label_smoothing=0.0):
        B = img.size(0)
        x = self.ln(self.patch_embed(patchify(img, self.patch))).unsqueeze(1)
        T = x.size(2)
        for _ in range(self.L):
            if self.use_ckpt and self.training:
                x = checkpoint(self._layer, x, B, T, use_reentrant=False)
            else:
                x = self._layer(x, B, T)
        logits = self.head(self.ln(x.squeeze(1).mean(1)))
        loss = None if targets is None else F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
        return logits, loss


class ViTLS(ViT):
    def forward(self, img, targets=None, label_smoothing=0.0):
        logits, _ = super().forward(img)
        loss = None if targets is None else F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
        return logits, loss


def make_vision(name, size, img, ch, n_classes, patch, dropout):
    (bl, bd, bh, bm), (vl, vd, vh) = PRESETS[size]
    if name in ("bdh", "bdh_causal"):
        return BDHVisionCk(img=img, ch=ch, patch=patch, n_classes=n_classes, n_layer=bl, n_embd=bd, n_head=bh,
                           mlp_internal_dim_multiplier=bm, dropout=dropout,
                           mode="causal" if name == "bdh_causal" else "bidirectional")
    if name == "vit":
        return ViTLS(img=img, ch=ch, patch=patch, n_classes=n_classes, n_layer=vl, d=vd, nh=vh, dropout=dropout)
    raise ValueError(name)


if __name__ == "__main__":
    for s in PRESETS:
        print(s, {m: f"{sum(p.numel() for p in make_vision(m, s, 32, 3, 10, 4, 0.1).parameters()) / 1e6:.2f}M"
                  for m in ("bdh", "vit")})
