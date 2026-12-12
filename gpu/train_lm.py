"""Byte-level language modelling on GPU: BDH (bdh.py), BDH Eq. (8), GPT-2.

examples:
  python gpu/train_lm.py --model bdh --size m --data enwik8 --steps 20000 --tag bdh_m_enwik8_s1
  python gpu/train_lm.py --model bdh_eq8 --size s --data enwik8 --hp gpu/results/hp_best/bdh_eq8_s_enwik8.json --seed 2
Result: gpu/results/lm/<tag>.json (curve, final val/test loss, bits per byte, speed, memory, sparsity, long context).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import (CKPT, TEXT_ROOT, Timer, autocast, device, env_info, lr_at, make_opt, make_scaler,  # noqa
                    n_params, opt_step, save_json, seed_all)
from resume import Resumer, rng_state, set_rng_state  # noqa: E402
from lm_models import make_lm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["bdh", "bdh_eq8", "gpt2"])
p.add_argument("--size", default="s", choices=["xs", "s", "m", "l"])
p.add_argument("--data", default="enwik8")
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--batch", type=int, default=32, help="sequences per optimizer step")
p.add_argument("--micro_batch", type=int, default=0, help="sequences per forward pass (0 = batch)")
p.add_argument("--block", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--beta2", type=float, default=0.95)
p.add_argument("--warmup", type=float, default=0.02, help="fraction of steps (<1) or number of steps")
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--hp", default=None, help="JSON with lr/wd/dropout/beta2/warmup that overrides the flags")
p.add_argument("--eval_every", type=int, default=500)
p.add_argument("--eval_batches", type=int, default=20)
p.add_argument("--final_eval_batches", type=int, default=200)
p.add_argument("--max_minutes", type=float, default=0, help="stop training after this much train time (0 = off)")
p.add_argument("--ckpt_layers", action="store_true", help="activation checkpointing per layer (BDH, saves memory)")
p.add_argument("--compile", action="store_true")
p.add_argument("--long_ctx", type=int, default=4, help="BDH only: evaluate at block * this many tokens (0 = skip)")
p.add_argument("--save", action="store_true", help="save model weights to CKPT/lm/<tag>.pt")
p.add_argument("--precision", default="auto", choices=["auto", "fp32"],
               help="auto = bf16 if the GPU has it, else fp16 + loss scaling (as the original train.py); fp32 = no AMP")
p.add_argument("--ckpt_every_min", type=float, default=10, help="training checkpoint interval (0 = no checkpoints)")
p.add_argument("--tag", default=None)
p.add_argument("--out", default="lm", help="subdirectory of gpu/results")
a = p.parse_args()
if a.hp:
    hp = json.load(open(a.hp))
    for k in ("lr", "wd", "dropout", "beta2", "warmup"):
        if k in hp:
            setattr(a, k, hp[k])
a.tag = a.tag or f"{a.model}_{a.size}_{a.data}_seed{a.seed}"
mb = a.micro_batch or a.batch
assert a.batch % mb == 0
warmup = int(a.warmup * a.steps) if a.warmup < 1 else int(a.warmup)

common.set_precision(a.precision)
dev = device()
seed_all(a.seed)
# Corpora read straight from existing plain-text files (a .txt file already is a byte sequence; nothing is copied):
# the official validation file is split in half: first half = validation (model selection), second half = test.
TXT = {"tinystories": (os.environ.get("BDH_TINYSTORIES", "/shared/sets/datasets/tinystories"),
                       "TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt")}
if a.data in TXT:
    base, ftr, fva = TXT[a.data]
    if not os.path.exists(os.path.join(base, ftr)):
        sys.exit(f"{os.path.join(base, ftr)} missing (set BDH_TINYSTORIES to the directory with the .txt files)")
    train = np.memmap(os.path.join(base, ftr), dtype=np.uint8, mode="r")
    _v = np.memmap(os.path.join(base, fva), dtype=np.uint8, mode="r")
    val, test = _v[:len(_v) // 2], _v[len(_v) // 2:]
else:
    d = os.path.join(TEXT_ROOT, a.data)
    if not os.path.exists(os.path.join(d, "train.bin")):
        sys.exit(f"{d}/train.bin missing: make it with gpu/prepare_text.py from the local copy of {a.data}")
    train = np.memmap(os.path.join(d, "train.bin"), dtype=np.uint8, mode="r")
    val = np.memmap(os.path.join(d, "val.bin"), dtype=np.uint8, mode="r")
    test = np.memmap(os.path.join(d, "test.bin"), dtype=np.uint8, mode="r")


def get_batch(arr, bs, block, gen):
    ix = torch.randint(0, len(arr) - block - 1, (bs,), generator=gen).tolist()
    buf = np.stack([arr[i:i + block + 1] for i in ix]).astype(np.int64)
    t = torch.from_numpy(buf)
    if dev.type == "cuda":
        t = t.pin_memory().to(dev, non_blocking=True)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()


model = make_lm(a.model, a.size, a.block, a.dropout).to(dev)
if a.ckpt_layers and hasattr(model, "use_ckpt"):
    model.use_ckpt = True
fwd = torch.compile(model) if a.compile else model
opt = make_opt(model, a.lr, a.wd, betas=(0.9, a.beta2))
scaler = make_scaler(dev)


@torch.no_grad()
def evaluate(arr, n, seed=1234, block=None, bs=None):
    model.eval()
    gen = torch.Generator().manual_seed(seed)  # same batches for every model
    ls = []
    for _ in range(n):
        x, y = get_batch(arr, bs or mb, block or a.block, gen)
        with autocast(dev):
            _, loss = fwd(x, y)
        ls.append(loss.item())
    model.train()
    return float(np.mean(ls))


log = {"args": vars(a), "params": n_params(model), "env": env_info(dev), "curve": [],
       "amp_dtype": str(common.amp_dtype(dev)), "skipped_steps": 0, "nonfinite_losses": 0}
timer, gen, run_loss, t0 = Timer(dev), torch.Generator().manual_seed(a.seed + 1000), [], time.time()
step, start, diverged = 0, 0, False
res = Resumer(a.tag, a.ckpt_every_min, enabled=a.ckpt_every_min > 0)
st = res.load()
if st:
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    scaler.load_state_dict(st["scaler"])
    set_rng_state(st["rng"], gen)
    log, start, run_loss, timer.total = st["log"], st["step"], st["run_loss"], st["train_time_s"]
    log.setdefault("resumed_at", []).append(start)
print(f"{a.tag}: {a.model}/{a.size} params={log['params'] / 1e6:.2f}M on {dev} ({log['amp_dtype']}) data={a.data} "
      f"lr={a.lr} wd={a.wd} drop={a.dropout}" + (f", resumed at step {start}" if start else ""), flush=True)
for step in range(start, a.steps + 1):
    if res.due():
        res.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                  "rng": rng_state(gen), "log": log, "step": step, "run_loss": run_loss, "train_time_s": timer.total})
        if res.stop:
            sys.exit(0)  # restarting the same command continues from here
    if (step % a.eval_every == 0 or step == a.steps) and not (start and step == start and log["curve"]
                                                               and log["curve"][-1]["step"] == step):
        v = evaluate(val, a.eval_batches)
        tr = float(np.mean(run_loss)) if run_loss else None
        log["curve"].append({"step": step, "tokens": step * a.batch * a.block, "train_time_s": timer.total,
                             "val": v, "train": tr})
        print(f"{a.tag} step {step} val {v:.4f} train {tr} t={timer.total / 60:.1f}min", flush=True)
        run_loss = []
        if not math.isfinite(v) or (step >= 1000 and v > 1.5 * log["curve"][0]["val"]):
            diverged = True
            print(f"{a.tag} diverged, stopping", flush=True)
            break
    if step == a.steps or (a.max_minutes and timer.total > 60 * a.max_minutes):
        break
    for g in opt.param_groups:
        g["lr"] = lr_at(step, a.steps, a.lr, warmup)
    with timer:
        tot = 0.0
        for _ in range(a.batch // mb):
            x, y = get_batch(train, mb, a.block, gen)
            with autocast(dev):
                _, loss = fwd(x, y)
            scaler.scale(loss * mb / a.batch).backward()
            lv = loss.item()
            if not math.isfinite(lv):
                log["nonfinite_losses"] += 1
            tot += lv * mb / a.batch
        log["skipped_steps"] += opt_step(model, opt, scaler, a.clip)
    if math.isfinite(tot):
        run_loss.append(tot)

log["steps_done"] = step
log["diverged"] = diverged
log["train_time_s"] = timer.total
log["wall_s"] = time.time() - t0
log["tokens_per_s"] = step * a.batch * a.block / max(timer.total, 1e-9)
if dev.type == "cuda":
    log["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
if not diverged:
    log["final_val"] = evaluate(val, a.final_eval_batches)
    log["final_test"] = evaluate(test, a.final_eval_batches, seed=4321)
    log["final_val_bpb"] = log["final_val"] / math.log(2)
    log["final_test_bpb"] = log["final_test"] / math.log(2)
    if a.model.startswith("bdh"):
        model.eval()
        model.stats = []
        with torch.no_grad(), autocast(dev):
            x, _ = get_batch(val, 4, a.block, torch.Generator().manual_seed(7))
            fwd(x)
        log["sparsity"] = model.stats
        model.stats = None
        if a.long_ctx:
            # loss by position on sequences longer than in training (GPT-2 has learned positions: cannot)
            L = a.block * a.long_ctx
            gen2, tot = torch.Generator().manual_seed(99), torch.zeros(L)
            with torch.no_grad():
                for _ in range(8):
                    x, y = get_batch(test, 1, L, gen2)
                    with autocast(dev):
                        logits, _ = fwd(x)
                    tot += torch.nn.functional.cross_entropy(logits[0].float(), y[0], reduction="none").cpu()
            tot /= 8
            edges = [0, a.block // 2, a.block] + [a.block * k for k in (2, 4, 8, 16) if a.block * k <= L]
            log["long_context"] = {f"{lo}-{hi}": tot[lo:hi].mean().item() for lo, hi in zip(edges, edges[1:])}
    print(f"{a.tag} FINAL val {log['final_val']:.4f} ({log['final_val_bpb']:.3f} bpb) "
          f"test {log['final_test_bpb']:.3f} bpb, {log['tokens_per_s'] / 1e3:.0f}k tok/s", flush=True)
save_json(log, a.out, f"{a.tag}.json")
res.finish({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
            "rng": rng_state(gen), "log": log, "step": step, "run_loss": run_loss, "train_time_s": timer.total,
            "args": vars(a)})
if a.save:
    os.makedirs(os.path.join(CKPT, "lm"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(CKPT, "lm", f"{a.tag}.pt"))
