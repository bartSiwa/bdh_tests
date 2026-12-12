"""Shared helpers for the GPU experiments: device, autocast, seeding, LR schedule, result files."""
import contextlib
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.environ.get("BDH_DATA", os.path.join(ROOT, "data"))
# Nothing is ever downloaded. Images are read from the existing dataset directory (torchvision layout),
# text from byte files made by prepare_text.py out of existing local copies.
_SHARED = "/shared/sets/datasets"  # GMUM
VISION_ROOT = os.environ.get("BDH_VISION_ROOT", _SHARED if os.path.isdir(_SHARED) else os.path.join(DATA, "vision"))
TEXT_ROOT = os.environ.get("BDH_TEXT_ROOT", os.path.join(DATA, "text"))
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
RESULTS = os.path.join(HERE, "results")
CKPT = os.environ.get("BDH_CKPT", os.path.join(ROOT, "ckpt"))


def device():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    return torch.device("cpu")


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (set before CUDA starts)
PRECISION = os.environ.get("BDH_PRECISION", "auto")  # auto | fp32 (set by --precision in the train scripts)


def amp_dtype(dev):
    """Like the original train.py: bf16 where the GPU supports it, otherwise fp16 (+ GradScaler)."""
    if PRECISION == "fp32":
        return None
    if dev.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return torch.bfloat16


def autocast(dev):
    dt = amp_dtype(dev)
    if dt is None:
        return contextlib.nullcontext()
    return torch.autocast(dev.type, dtype=dt)


def make_scaler(dev):
    """Loss scaling, needed only for fp16 (e.g. RTX 2080 Ti); a no-op otherwise. Same as the original train.py."""
    return torch.amp.GradScaler(dev.type, enabled=amp_dtype(dev) == torch.float16)


def set_precision(p):
    global PRECISION
    PRECISION = p


def opt_step(model, opt, scaler, clip):
    """unscale -> clip -> step -> update. Returns True if the step was skipped (inf/NaN gradients under fp16)."""
    scaler.unscale_(opt)
    if clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    before = scaler.get_scale() if scaler.is_enabled() else None
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return scaler.is_enabled() and scaler.get_scale() < before


def seed_all(s):
    """Seeds every generator and switches PyTorch to deterministic kernels, so that a run is repeatable and a
    resumed run continues exactly as an uninterrupted one would (same hardware and software)."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def lr_at(step, total, lr, warmup, min_ratio=0.1):
    """Linear warmup, then cosine decay to min_ratio * lr."""
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def git_rev():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def git_dirty():
    try:
        out = subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"],
                                      stderr=subprocess.DEVNULL).decode()
        return bool(out.strip())
    except Exception:
        return None


def env_info(dev):
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": str(dev), "git": git_rev(), "git_dirty": git_dirty(), "host": os.uname().nodename,
            "argv": sys.argv, "deterministic": torch.are_deterministic_algorithms_enabled()}
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name()
    return info


def save_json(obj, *parts):
    path = os.path.join(RESULTS, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
    return path


def make_opt(model, lr, wd, betas=(0.9, 0.95)):
    """AdamW; weight decay on matrices only (not on biases / LayerNorm gains / 1-D params)."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    kw = {"fused": True} if next(model.parameters()).is_cuda else {}
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=betas, **kw)


class Timer:
    """Accumulates wall time of training steps only (synchronises CUDA so the numbers are real)."""

    def __init__(self, dev):
        self.dev, self.total = dev, 0.0

    def __enter__(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        self.t = time.time()

    def __exit__(self, *a):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        self.total += time.time() - self.t
