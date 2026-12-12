"""In-context learning on Omniglot: BDH vs GPT-2 (RoPE) vs ProtoNet. See gpu/icl_data.py for the episode format.

examples:
  python gpu/train_icl.py --model bdh --lr 2e-3 --steps 5000 --out icl_hp --tag bdh_lr0.002
  python gpu/train_icl.py --model gpt2 --hp gpu/results/hp_best/icl_gpt2.json --steps 30000 --seed 2 --full_eval --save
Training: N (classes) uniform in [nmin, nmax], K (shots) uniform in [kmin, kmax], new random labels in every episode.
Every --eval_every steps: query accuracy on validation characters (N,K) = (5,1), (5,5), (10,1) -> learning curve.
--full_eval at the end: test alphabets (never seen), grid of N and K incl. beyond the training range, memory ablation,
accuracy by position (how many earlier examples of the class), BDH sparsity.
Result: gpu/results/<out>/<tag>.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import CKPT, Timer, autocast, device, env_info, lr_at, make_opt, make_scaler, n_params, opt_step, save_json, seed_all  # noqa: E402,E501
from icl_data import Episodes, load, splits  # noqa: E402
from icl_models import make  # noqa: E402
from resume import Resumer, rng_state, set_rng_state  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["bdh", "gpt2", "proto"])
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--warmup", type=float, default=0.02)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--nmin", type=int, default=2)
p.add_argument("--nmax", type=int, default=10)
p.add_argument("--kmin", type=int, default=1)
p.add_argument("--kmax", type=int, default=5)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--hp", default=None, help="JSON with lr/wd that overrides the flags")
p.add_argument("--eval_every", type=int, default=500)
p.add_argument("--val_episodes", type=int, default=500)
p.add_argument("--test_episodes", type=int, default=5000)
p.add_argument("--full_eval", action="store_true")
p.add_argument("--precision", default="fp32", choices=["auto", "fp32"])
p.add_argument("--ckpt_every_min", type=float, default=10)
p.add_argument("--save", action="store_true")
p.add_argument("--init_encoder", default=None, help="state dict (e.g. a trained ProtoNet) whose enc.* initialises the encoder")
p.add_argument("--freeze_encoder", action="store_true", help="keep the initialised encoder fixed")
p.add_argument("--layout", default="pair", choices=["pair", "fused"],
               help="pair: image and label are separate tokens; fused: one token per example (image+label), "
                    "N queries per episode (ProtoNet always uses one query)")
p.add_argument("--tag", default=None)
p.add_argument("--out", default="icl")
a = p.parse_args()
if a.hp:
    hp = json.load(open(a.hp))
    for k in ("lr", "wd"):
        if k in hp:
            setattr(a, k, hp[k])
a.tag = a.tag or f"{a.model}_seed{a.seed}"
common.set_precision(a.precision)
dev = device()
seed_all(a.seed)

data = splits(load())
train_ep = Episodes(data["train"], dev, augment=True)
val_ep = Episodes(data["val"], dev)
test_ep = Episodes(data["test"], dev)
FUSED = a.layout == "fused" and a.model != "proto"
model = make(a.model, a.dropout, a.layout if a.model != "proto" else "pair").to(dev)
if a.init_encoder:
    sd = torch.load(a.init_encoder, map_location="cpu")
    model.enc.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("enc.")})
    if a.freeze_encoder:
        model.enc.requires_grad_(False)
        model.enc.eval()  # BatchNorm statistics fixed as well
opt = make_opt(model, a.lr, a.wd)
scaler = make_scaler(dev)
warm = int(a.warmup * a.steps) if a.warmup < 1 else int(a.warmup)
VAL = [(5, 1), (5, 5), (10, 1)]
TEST = [(5, 1), (5, 3), (5, 5), (10, 1), (10, 3), (10, 5),            # inside the training range
        (15, 1), (15, 5), (20, 1), (20, 5),                            # more classes than in training
        (5, 7), (5, 10),                                               # more shots than in training
        (20, 10)]                                                      # both: 401 tokens, 4x the training length


def loss_fn(logits, lab, seen):
    mask = seen.clone()
    if a.model == "proto":  # ProtoNet predicts only the query
        mask[:, :-1] = False
    return F.cross_entropy(logits[mask], lab[mask])


@torch.no_grad()
def accuracy(ep, N, K, n_ep, seed, ablate=False, by_position=False):
    model.eval()
    model.set_ablate(ablate)
    gen = torch.Generator(device=dev).manual_seed(seed)
    bs = max(10, min(250, 20000 // (2 * N * K + 1)))
    correct, total, pos_c, pos_n = 0, 0, {}, {}
    while total < n_ep:
        b = min(bs, n_ep - total)
        imgs, lab, seen, prior = ep.sample(b, N, K, gen, all_queries=FUSED)
        nq = N if FUSED else 1
        with autocast(dev):
            logits = model(imgs, lab, nq)
        pred = logits.float().argmax(-1)
        correct += (pred[:, -nq:] == lab[:, -nq:]).float().mean(1).sum().item()  # per episode: share of queries right
        total += b
        if by_position and a.model != "proto" and not FUSED:
            ok = pred == lab
            for k in range(1, K + 1):
                m = (prior == k)
                m[:, -1] = False  # the query is counted separately
                pos_c[k] = pos_c.get(k, 0) + (ok & m).sum().item()
                pos_n[k] = pos_n.get(k, 0) + m.sum().item()
    model.set_ablate(False)
    model.train()
    if a.freeze_encoder:
        model.enc.eval()
    out = {"acc": correct / total, "episodes": total}
    if by_position:
        out["by_prior"] = {k: pos_c[k] / pos_n[k] for k in pos_n if pos_n[k]}
    return out


def val_score(n_ep, seed=1234):
    r = {f"{N}w{K}s": accuracy(val_ep, N, K, n_ep, seed + 17 * N + K)["acc"] for N, K in VAL}
    return sum(r.values()) / len(r), r


log = {"args": vars(a), "params": n_params(model), "env": env_info(dev), "curve": [], "skipped_steps": 0,
       "n_classes": {k: int(v.size(0)) for k, v in data.items()}}
timer, t0 = Timer(dev), time.time()
gen_nk = torch.Generator().manual_seed(a.seed + 7)
gen_ep = torch.Generator(device=dev).manual_seed(a.seed + 11)
start, run_loss = 0, []
res = Resumer(a.tag, a.ckpt_every_min, enabled=a.ckpt_every_min > 0)
st = res.load()
if st:
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    scaler.load_state_dict(st["scaler"])
    set_rng_state(st["rng"], gen_nk, gen_ep)
    log, start, run_loss, timer.total = st["log"], st["step"], st["run_loss"], st["train_time_s"]
    log.setdefault("resumed_at", []).append(start)
print(f"{a.tag}: {a.model} params={log['params'] / 1e6:.2f}M on {dev} lr={a.lr} wd={a.wd} "
      f"classes {log['n_classes']}" + (f", resumed at {start}" if start else ""), flush=True)
step = start
for step in range(start, a.steps + 1):
    if res.due():
        res.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                  "rng": rng_state(gen_nk, gen_ep), "log": log, "step": step, "run_loss": run_loss,
                  "train_time_s": timer.total})
        if res.stop:
            sys.exit(0)
    if step % a.eval_every == 0 or step == a.steps:
        if not (log["curve"] and log["curve"][-1]["step"] == step):
            v, parts = val_score(a.val_episodes)
            tr = sum(run_loss) / len(run_loss) if run_loss else None
            log["curve"].append({"step": step, "val_acc": v, **parts, "train_loss": tr, "train_time_s": timer.total})
            print(f"{a.tag} step {step} val {v:.3f} {parts} loss {tr} t={timer.total / 60:.1f}min", flush=True)
            run_loss = []
    if step == a.steps:
        break
    N = int(torch.randint(a.nmin, a.nmax + 1, (1,), generator=gen_nk))
    K = int(torch.randint(a.kmin, a.kmax + 1, (1,), generator=gen_nk))
    for g in opt.param_groups:
        g["lr"] = lr_at(step, a.steps, a.lr, warm)
    with timer:
        imgs, lab, seen, _ = train_ep.sample(a.batch, N, K, gen_ep, all_queries=FUSED)
        with autocast(dev):
            loss = loss_fn(model(imgs, lab, N if FUSED else 1).float(), lab, seen)
        scaler.scale(loss).backward()
        log["skipped_steps"] += opt_step(model, opt, scaler, a.clip)
    lv = loss.item()
    if math.isfinite(lv):
        run_loss.append(lv)

log["steps_done"] = step
log["train_time_s"] = timer.total
log["wall_s"] = time.time() - t0
if dev.type == "cuda":
    log["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
log["final_val_acc"], log["final_val"] = val_score(2000, seed=999)
print(f"{a.tag} FINAL val {log['final_val_acc']:.4f} {log['final_val']}", flush=True)
if a.full_eval:
    log["test"] = {}
    for N, K in TEST:
        r = accuracy(test_ep, N, K, a.test_episodes, seed=50000 + 100 * N + K, by_position=(N, K) in ((5, 10), (20, 10)))
        log["test"][f"{N}w{K}s"] = r
        print(f"{a.tag} test {N}-way {K}-shot: {r['acc']:.4f}", flush=True)
    log["ablation"] = {f"{N}w{K}s": accuracy(test_ep, N, K, 2000, seed=60000 + 100 * N + K, ablate=True)["acc"]
                       for N, K in ((5, 1), (5, 5))} if a.model != "proto" else None
    print(f"{a.tag} memory ablation: {log['ablation']}", flush=True)
    if a.model == "bdh":
        model.eval()
        model.core.stats = []
        with torch.no_grad():
            imgs, lab, _, _ = test_ep.sample(50, 5, 5, torch.Generator(device=dev).manual_seed(7), all_queries=FUSED)
            model(imgs, lab, 5 if FUSED else 1)
        log["sparsity"] = model.core.stats
        model.core.stats = None
save_json(log, a.out, f"{a.tag}.json")
res.finish({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
            "rng": rng_state(gen_nk, gen_ep), "log": log, "step": step, "run_loss": run_loss,
            "train_time_s": timer.total, "args": vars(a)})
if a.save:
    os.makedirs(os.path.join(CKPT, "icl"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(CKPT, "icl", f"{a.tag}.pt"))
