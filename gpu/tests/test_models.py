"""Checks that the GPU re-implementations compute exactly what the originals do.

run: python gpu/tests/test_models.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.path.dirname(HERE)
ROOT = os.path.dirname(GPU)
sys.path[:0] = [GPU, ROOT, os.path.join(ROOT, "experiments")]
import bdh  # noqa: E402
from bdh_eq8 import BDHEq8 as Eq8Original  # noqa: E402
from lm_models import BDHCode, BDHEq8  # noqa: E402

torch.manual_seed(0)
cfg = bdh.BDHConfig(n_layer=3, n_embd=64, n_head=2, mlp_internal_dim_multiplier=8, dropout=0.0)
idx = torch.randint(0, 256, (2, 40))
for new_cls, old_cls in ((BDHCode, bdh.BDH), (BDHEq8, Eq8Original)):
    old = old_cls(cfg).eval()
    new = new_cls(cfg).eval()
    new.load_state_dict(old.state_dict())
    lo, _ = old(idx)
    ln, _ = new(idx)
    assert torch.allclose(lo, ln, atol=1e-5), (new_cls.__name__, (lo - ln).abs().max())
    # activation checkpointing must give the same loss and gradients
    new.train()
    new.use_ckpt = False
    _, l1 = new(idx, idx)
    g1 = torch.autograd.grad(l1, new.encoder)[0]
    new.use_ckpt = True
    _, l2 = new(idx, idx)
    g2 = torch.autograd.grad(l2, new.encoder)[0]
    assert torch.allclose(l1, l2) and torch.allclose(g1, g2, atol=1e-6), new_cls.__name__
    print(f"{new_cls.__name__}: same logits as {old_cls.__module__}.{old_cls.__name__}, checkpointing OK")

from vision_models import BDHVisionCk  # noqa: E402  (also puts experiments/vision on sys.path)
from bdh_vision import BDHVision  # noqa: E402

for mode in ("bidirectional", "causal"):
    old = BDHVision(img=16, ch=3, patch=4, n_layer=2, n_embd=32, n_head=2, mlp_internal_dim_multiplier=4,
                    dropout=0.0, mode=mode).eval()
    new = BDHVisionCk(img=16, ch=3, patch=4, n_layer=2, n_embd=32, n_head=2, mlp_internal_dim_multiplier=4,
                      dropout=0.0, mode=mode).eval()
    new.load_state_dict(old.state_dict())
    img = torch.randn(3, 3, 16, 16)
    assert torch.allclose(old(img)[0], new(img)[0], atol=1e-5), mode
    print(f"BDHVisionCk ({mode}): same logits as bdh_vision.BDHVision")
