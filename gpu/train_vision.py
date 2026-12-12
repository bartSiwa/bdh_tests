"""Image classification on GPU: BDH-Vision vs ViT on several datasets.

datasets: mnist, fashion, cifar10, cifar100, svhn, read from an existing directory in torchvision layout
(--root or env BDH_VISION_ROOT); nothing is downloaded:
  ROOT/MNIST/raw/*, ROOT/FashionMNIST/raw/*, ROOT/cifar-10-batches-py/, ROOT/cifar-100-python/,
  ROOT/train_32x32.mat + ROOT/test_32x32.mat (SVHN)
examples:
  python gpu/train_vision.py --model bdh --size s --data cifar10 --epochs 200 --tag bdh_s_cifar10_seed1
  python gpu/train_vision.py --model vit --size s --data cifar10 --epochs 200 --hp gpu/results/hp_best/vit_s_cifar10.json
  python gpu/train_vision.py --model vit --size s --data cifar10 --epochs 2000 --max_minutes 180   # equal-time run
Result: gpu/results/vision/<tag>.json (per-epoch test accuracy and time, final accuracy, images/s, memory, sparsity).
With --holdout N the last N training images are a validation set (used by the hyperparameter search, never test).
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import (CKPT, VISION_ROOT, Timer, autocast, device, env_info, lr_at, make_opt, make_scaler,  # noqa
                    n_params, opt_step, save_json, seed_all)
from resume import Resumer, rng_state, set_rng_state  # noqa: E402
from vision_models import make_vision  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["bdh", "bdh_causal", "vit"])
p.add_argument("--size", default="s", choices=["xs", "s", "m"])
p.add_argument("--data", default="cifar10", choices=["mnist", "fashion", "cifar10", "cifar100", "svhn"])
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--warmup_epochs", type=float, default=5)
p.add_argument("--label_smoothing", type=float, default=0.1)
p.add_argument("--mixup", type=float, default=0.0, help="mixup alpha (0 = off)")
p.add_argument("--patch", type=int, default=4)
p.add_argument("--holdout", type=int, default=0)
p.add_argument("--hp", default=None)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--max_minutes", type=float, default=0)
p.add_argument("--ckpt_layers", action="store_true")
p.add_argument("--compile", action="store_true")
p.add_argument("--save", action="store_true")
p.add_argument("--precision", default="auto", choices=["auto", "fp32"])
p.add_argument("--ckpt_every_min", type=float, default=10, help="training checkpoint interval (0 = no checkpoints)")
p.add_argument("--tag", default=None)
p.add_argument("--out", default="vision")
p.add_argument("--root", default=VISION_ROOT, help="existing dataset directory")
a = p.parse_args()
if a.hp:
    hp = json.load(open(a.hp))
    for k in ("lr", "wd", "dropout"):
        if k in hp:
            setattr(a, k, hp[k])
a.tag = a.tag or f"{a.model}_{a.size}_{a.data}_seed{a.seed}"
common.set_precision(a.precision)
dev = device()
seed_all(a.seed)

# ---------------- data: everything as uint8 tensors on the GPU ----------------
root = a.root
TV = {"mnist": torchvision.datasets.MNIST, "fashion": torchvision.datasets.FashionMNIST,
      "cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}


def load(train):
    try:
        if a.data == "svhn":
            ds = torchvision.datasets.SVHN(root, split="train" if train else "test", download=False)
            return torch.from_numpy(ds.data), torch.from_numpy(ds.labels).long()
        ds = TV[a.data](root, train=train, download=False)
    except (RuntimeError, FileNotFoundError) as e:
        sys.exit(f"{a.data} not found under {root} ({e}). Point --root / BDH_VISION_ROOT at the existing "
                 "dataset directory; this script never downloads.")
    x = torch.as_tensor(ds.data)
    x = x.unsqueeze(1) if x.dim() == 3 else x.permute(0, 3, 1, 2)  # N C H W
    return x, torch.as_tensor(ds.targets).long()


xtr, ytr = load(True)
xte, yte = load(False)
if a.holdout:
    xte, yte = xtr[-a.holdout:], ytr[-a.holdout:]  # validation, not test
    xtr, ytr = xtr[:-a.holdout], ytr[:-a.holdout]
C, H = xtr.shape[1], xtr.shape[2]
NCLS = int(ytr.max()) + 1
FLIP = a.data in ("fashion", "cifar10", "cifar100")  # digits must not be mirrored
mean = xtr.float().div(255).mean((0, 2, 3)).view(1, C, 1, 1).to(dev)
std = xtr.float().div(255).std((0, 2, 3)).view(1, C, 1, 1).to(dev)
xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)


def norm(x):
    return (x.float() / 255 - mean) / std


def augment(x, gen):
    """per-image random crop (zero = mean padding of 4 px for 32 px, 2 px for 28 px) and optional flip"""
    B, pad = x.size(0), 4 if H == 32 else 2
    x = F.pad(norm(x), (pad,) * 4)  # 0 after normalisation = mean colour
    oy = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=gen)
    ox = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=gen)
    r = (oy[:, None] + torch.arange(H, device=dev))[:, None, :, None]
    c = (ox[:, None] + torch.arange(H, device=dev))[:, None, None, :]
    x = x[torch.arange(B, device=dev)[:, None, None, None], torch.arange(C, device=dev)[None, :, None, None], r, c]
    if FLIP:
        f = torch.rand(B, device=dev, generator=gen) < 0.5
        x = torch.where(f.view(B, 1, 1, 1), x.flip(3), x)
    return x


model = make_vision(a.model, a.size, H, C, NCLS, a.patch, a.dropout).to(dev)
if a.ckpt_layers and hasattr(model, "use_ckpt"):
    model.use_ckpt = True
fwd = torch.compile(model) if a.compile else model
opt = make_opt(model, a.lr, a.wd, betas=(0.9, 0.999))
scaler = make_scaler(dev)


@torch.no_grad()
def evaluate():
    model.eval()
    correct, loss = 0, 0.0
    for k in range(0, len(xte), 1000):
        with autocast(dev):
            lg, l = fwd(norm(xte[k:k + 1000]), yte[k:k + 1000])
        correct += (lg.argmax(-1) == yte[k:k + 1000]).sum().item()
        loss += l.float().item() * len(lg)
    model.train()
    return correct / len(xte), loss / len(xte)


spe = len(xtr) // a.batch
total = a.epochs * spe
warm = int(a.warmup_epochs * spe)
gen = torch.Generator(device=dev).manual_seed(a.seed)
log = {"args": vars(a), "params": n_params(model), "env": env_info(dev), "n_train": len(xtr),
       "eval_set": "val (holdout)" if a.holdout else "test", "curve": [],
       "amp_dtype": str(common.amp_dtype(dev)), "skipped_steps": 0}
timer, step, t0 = Timer(dev), 0, time.time()
ep0, b0, perm, tl = 0, 0, None, None
res = Resumer(a.tag, a.ckpt_every_min, enabled=a.ckpt_every_min > 0)
st = res.load()
if st:
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    scaler.load_state_dict(st["scaler"])
    set_rng_state(st["rng"], gen)
    log, step, timer.total = st["log"], st["step"], st["train_time_s"]
    ep0, b0, perm, tl = st["epoch"], st["batch"], st["perm"].to(dev), st["tl"].to(dev)
    log.setdefault("resumed_at", []).append(step)
print(f"{a.tag}: {a.model}/{a.size} params={log['params'] / 1e6:.2f}M {a.data} {tuple(xtr.shape)} on {dev} "
      f"({log['amp_dtype']})" + (f", resumed in epoch {ep0 + 1}" if st else ""), flush=True)
ep = ep0
for ep in range(ep0, a.epochs):
    if perm is None:  # a fresh epoch (a resumed one keeps its order and running loss)
        perm = torch.randperm(len(xtr), device=dev, generator=gen)
        tl = torch.zeros((), device=dev)
    for b in range(b0, spe):
        if res.due():
            res.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                      "rng": rng_state(gen), "log": log, "step": step, "train_time_s": timer.total,
                      "epoch": ep, "batch": b, "perm": perm.cpu(), "tl": tl.cpu()})
            if res.stop:
                sys.exit(0)  # restarting the same command continues from here
        with timer:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, a.lr, warm, min_ratio=0.0)
            idx = perm[b * a.batch:(b + 1) * a.batch]
            x, y = augment(xtr[idx], gen), ytr[idx]
            with autocast(dev):
                if a.mixup:
                    lam = torch.distributions.Beta(a.mixup, a.mixup).sample().item()
                    j = torch.randperm(len(x), device=dev, generator=gen)
                    lg, _ = fwd(lam * x + (1 - lam) * x[j])
                    loss = lam * F.cross_entropy(lg, y, label_smoothing=a.label_smoothing) + \
                        (1 - lam) * F.cross_entropy(lg, y[j], label_smoothing=a.label_smoothing)
                else:
                    _, loss = fwd(x, y, label_smoothing=a.label_smoothing)
            scaler.scale(loss).backward()
            log["skipped_steps"] += opt_step(model, opt, scaler, 1.0)
            tl += loss.detach().float()
            step += 1
    perm, b0 = None, 0
    acc, el = evaluate()
    log["curve"].append({"epoch": ep + 1, "train_loss": (tl / spe).item(), "eval_acc": acc, "eval_loss": el,
                         "train_time_s": timer.total})
    print(f"{a.tag} ep {ep + 1} train {log['curve'][-1]['train_loss']:.4f} {log['eval_set']} acc {acc:.4f} "
          f"t={timer.total / 60:.1f}min", flush=True)
    if el != el:  # NaN
        log["diverged"] = True
        break
    if a.max_minutes and timer.total > 60 * a.max_minutes:
        break

log["epochs_done"] = ep + 1
log["train_time_s"] = timer.total
log["wall_s"] = time.time() - t0
acc, el = evaluate()
log["final_val_acc" if a.holdout else "final_test_acc"] = acc
log["final_eval_loss"] = el
if dev.type == "cuda":
    log["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
model.eval()
with torch.no_grad(), autocast(dev):
    xb = norm(xte[:1000])
    fwd(xb)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(5):
        fwd(xb)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    log["infer_img_per_s"] = 5000 / (time.time() - t)
    if a.model.startswith("bdh"):
        model.stats = []
        fwd(xb[:500])
        log["sparsity"] = model.stats
        model.stats = None
print(f"{a.tag} FINAL {log['eval_set']} acc {acc:.4f}, {log['infer_img_per_s']:.0f} img/s", flush=True)
save_json(log, a.out, f"{a.tag}.json")
res.finish({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
            "rng": rng_state(gen), "log": log, "step": step, "train_time_s": timer.total, "args": vars(a)})
if a.save:
    os.makedirs(os.path.join(CKPT, "vision"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(CKPT, "vision", f"{a.tag}.pt"))
