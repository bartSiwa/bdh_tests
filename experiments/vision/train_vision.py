"""Fashion-MNIST: BDH-Vision vs ViT under identical training settings.

usage: python experiments/vision/train_vision.py MODEL EPOCHS TAG     MODEL in {bdh, bdh_causal, vit}
"""
import json
import math
import os
import sys
import time

import torch
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from bdh_vision import BDHVision, ViT  # noqa: E402

BATCH, LR, WD, WARMUP_EPOCHS = 128, 2e-3, 0.05, 1
MEAN, STD = 0.2860, 0.3530


def load(train):
    ds = torchvision.datasets.FashionMNIST(os.path.join(ROOT, "data"), train=train, download=True)
    x = (ds.data.float() / 255 - MEAN) / STD
    return x.unsqueeze(1), ds.targets


def augment(x, gen):
    """random crop (pad 2) + horizontal flip, on a whole batch tensor"""
    B = x.size(0)
    xp = torch.nn.functional.pad(x, (2, 2, 2, 2), value=-MEAN / STD)
    i, j = torch.randint(0, 5, (2,), generator=gen).tolist()
    x = xp[:, :, i:i + 28, j:j + 28]
    flip = torch.rand(B, generator=gen) < 0.5
    return torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)


def make(name):
    if name == "bdh":
        return BDHVision(mode="bidirectional")
    if name == "bdh_causal":
        return BDHVision(mode="causal")
    if name == "vit":
        return ViT()
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    correct, loss = 0, 0.0
    for k in range(0, len(x), 1000):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, l = model(x[k:k + 1000], y[k:k + 1000])
        correct += (logits.argmax(-1) == y[k:k + 1000]).sum().item()
        loss += l.item() * len(logits)
    model.train()
    return correct / len(x), loss / len(x)


def main():
    name, epochs, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    torch.manual_seed(1337)
    xtr, ytr = load(True)
    xte, yte = load(False)
    model = make(name)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps_per_epoch = len(xtr) // BATCH
    total = epochs * steps_per_epoch
    gen = torch.Generator().manual_seed(0)
    log = {"model": name, "params": n_params, "epochs": epochs, "curve": []}
    print(f"{tag}: {name} params={n_params}", flush=True)
    step, train_time = 0, 0.0
    for ep in range(epochs):
        perm = torch.randperm(len(xtr), generator=gen)
        ep_loss = []
        for b in range(steps_per_epoch):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            warm = WARMUP_EPOCHS * steps_per_epoch
            lr = LR * (step + 1) / warm if step < warm else \
                0.5 * LR * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
            for g in opt.param_groups:
                g["lr"] = lr
            ts = time.time()
            x = augment(xtr[idx], gen)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                _, loss = model(x, ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            train_time += time.time() - ts
            ep_loss.append(loss.item())
            step += 1
        acc, tl = evaluate(model, xte, yte)
        log["curve"].append({"epoch": ep + 1, "train_loss": sum(ep_loss) / len(ep_loss),
                             "test_acc": acc, "test_loss": tl, "train_time_s": train_time})
        print(f"{tag} ep {ep + 1} train {log['curve'][-1]['train_loss']:.4f} "
              f"test_acc {acc:.4f} t={train_time:.0f}s", flush=True)
    log["final_test_acc"], log["final_test_loss"] = evaluate(model, xte, yte)
    log["train_time_s"] = train_time
    # inference throughput (images / s, 4 threads, bf16, batch 1000)
    model.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        model(xte[:1000])
        t = time.time()
        model(xte[:2000])
        log["infer_img_per_s"] = 2000 / (time.time() - t)
        if name.startswith("bdh"):
            _, _, st = model(xte[:500], return_stats=True)
            log["sparsity"] = [{"layer": i, "x_active": a, "y_active": b, "xy_active": c}
                               for i, (a, b, c) in enumerate(st)]
    print(f"{tag} FINAL test_acc {log['final_test_acc']:.4f}", flush=True)
    out = os.path.join(ROOT, "experiments", "results", "vision")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{tag}.json"), "w") as f:
        json.dump(log, f, indent=1)
    os.makedirs(os.path.join(ROOT, "experiments", "ckpt"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ROOT, "experiments", "ckpt", f"vision_{tag}.pt"))


if __name__ == "__main__":
    main()
