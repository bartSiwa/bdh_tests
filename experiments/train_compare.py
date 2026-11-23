"""Train BDH / GPT-2-style / LSTM on tiny Shakespeare (bytes) under identical settings.

usage: python experiments/train_compare.py MODEL STEPS TAG [SEED]
(default seeds: torch 1337, data order 42; with SEED: torch SEED, data order SEED + 1)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
import bdh  # noqa: E402  (the unmodified model from the repo)
import models  # noqa: E402

BLOCK, BATCH, LR, WD, WARMUP = 256, 16, 1e-3, 0.1, 50
EVAL_EVERY, EVAL_BATCHES, FINAL_EVAL_BATCHES = 100, 16, 100
DATA = np.memmap(os.path.join(ROOT, "input.txt"), dtype=np.uint8, mode="r")
SPLIT = int(0.9 * len(DATA))


def make(name):
    if name == "bdh":
        return bdh.BDH(bdh.BDHConfig(n_layer=6, n_embd=128, n_head=4,
                                     mlp_internal_dim_multiplier=32, dropout=0.1))
    if name == "bdh_eq8":
        from bdh_eq8 import BDHEq8
        return BDHEq8(bdh.BDHConfig(n_layer=6, n_embd=128, n_head=4,
                                    mlp_internal_dim_multiplier=32, dropout=0.1))
    if name == "gpt2":
        return models.GPT2(n_layer=8, d=128, nh=4, block_size=BLOCK, dropout=0.1)
    if name == "lstm":
        return models.LSTMLM(d=128, hidden=336, layers=2, dropout=0.1)
    raise ValueError(name)


def batch(split, gen, bs=BATCH, block=BLOCK):
    lo, hi = (0, SPLIT) if split == "train" else (SPLIT, len(DATA))
    ix = torch.randint(lo, hi - block - 1, (bs,), generator=gen)
    x = torch.stack([torch.from_numpy(DATA[i:i + block].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(DATA[i + 1:i + 1 + block].astype(np.int64)) for i in ix])
    return x, y


@torch.no_grad()
def evaluate(model, n_batches):
    model.eval()
    gen = torch.Generator().manual_seed(1234)  # same val batches for every model
    losses = []
    for _ in range(n_batches):
        x, y = batch("val", gen)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def lr_at(step, total):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    p = (step - WARMUP) / max(1, total - WARMUP)
    return 1e-4 + 0.5 * (LR - 1e-4) * (1 + math.cos(math.pi * p))


def main():
    name, steps, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else None
    torch.manual_seed(1337 if seed is None else seed)
    model = make(name)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(42 if seed is None else seed + 1)
    log = {"model": name, "params": n_params, "steps": steps, "batch": BATCH,
           "block": BLOCK, "seed": seed, "curve": []}
    print(f"{tag}: {name} params={n_params}", flush=True)
    t0, train_time, run_loss = time.time(), 0.0, []
    for step in range(steps + 1):
        if step % EVAL_EVERY == 0 or step == steps:
            v = evaluate(model, EVAL_BATCHES)
            tr = float(np.mean(run_loss)) if run_loss else None
            log["curve"].append({"step": step, "tokens": step * BATCH * BLOCK,
                                 "train_time_s": train_time, "val": v, "train": tr})
            print(f"{tag} step {step} val {v:.4f} train {tr} t={train_time:.0f}s", flush=True)
            run_loss = []
        if step == steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps)
        ts = time.time()
        x, y = batch("train", gen)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        train_time += time.time() - ts
        run_loss.append(loss.item())
    log["final_val"] = evaluate(model, FINAL_EVAL_BATCHES)
    log["final_val_bpb"] = log["final_val"] / math.log(2)
    log["train_time_s"] = train_time
    log["s_per_step"] = train_time / steps
    log["wall_s"] = time.time() - t0
    print(f"{tag} FINAL val {log['final_val']:.4f} ({log['final_val_bpb']:.3f} bpb)", flush=True)
    os.makedirs(os.path.join(ROOT, "experiments", "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "experiments", "ckpt"), exist_ok=True)
    with open(os.path.join(ROOT, "experiments", "results", f"{tag}.json"), "w") as f:
        json.dump(log, f, indent=1)
    torch.save(model.state_dict(), os.path.join(ROOT, "experiments", "ckpt", f"{tag}.pt"))


if __name__ == "__main__":
    main()
