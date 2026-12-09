"""Grokking on modular arithmetic (Power et al. 2022): does BDH generalise long after memorising, like Transformers?

Task: "a op b =" -> c (mod p), p = 97. A fraction of all p*p pairs is used for training, the rest is validation.
Models see 4 tokens [a, op, b, =] and predict c at the last position.
Setting as in the grokking literature: AdamW, lr 1e-3, betas (0.9, 0.98), weight decay 1.0, batch 512, no dropout.

examples:
  python gpu/grokking.py --model bdh --op add --frac 0.3 --seed 1
  python gpu/grokking.py --model gpt2 --op div --frac 0.5 --wd 0.1
Result: gpu/results/grok/<tag>.json with train/val accuracy every --eval_every steps,
the step where train acc and val acc first reach 99%, the parameter norm, and BDH sparsity.
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import Timer, autocast, device, env_info, make_opt, make_scaler, n_params, opt_step, save_json, seed_all  # noqa
from lm_models import BDHCode, BDHEq8, base_models, bdh  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["bdh", "bdh_eq8", "gpt2"])
p.add_argument("--op", default="add", choices=["add", "sub", "div", "poly"])
p.add_argument("--p", type=int, default=97)
p.add_argument("--frac", type=float, default=0.3)
p.add_argument("--steps", type=int, default=50000)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1.0)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--n_layer", type=int, default=2)
p.add_argument("--d", type=int, default=128)
p.add_argument("--mult", type=int, default=16, help="BDH: neurons n = mult * d")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--stop_after_grok", type=int, default=5000, help="stop this many steps after val acc >= 99%% (0 = never)")
p.add_argument("--precision", default="auto", choices=["auto", "fp32"])
p.add_argument("--tag", default=None)
p.add_argument("--out", default="grok")
a = p.parse_args()
a.tag = a.tag or f"{a.model}_{a.op}_frac{a.frac:g}_wd{a.wd:g}_seed{a.seed}"

common.set_precision(a.precision)
dev = device()
seed_all(a.seed)
P = a.p
A, B = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
A, B = A.flatten(), B.flatten()
if a.op == "div":  # a / b = a * b^(p-2) mod p, b != 0
    keep = B != 0
    A, B = A[keep], B[keep]
    C = (A * torch.tensor([pow(int(b), P - 2, P) for b in B])) % P
elif a.op == "add":
    C = (A + B) % P
elif a.op == "sub":
    C = (A - B) % P
else:
    C = (A * A + A * B + B * B) % P
X = torch.stack([A, torch.full_like(A, P), B, torch.full_like(A, P + 1)], 1)  # [a, op, b, =]
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(a.seed))
n_tr = int(a.frac * len(X))
tr, va = perm[:n_tr], perm[n_tr:]
Xtr, Ctr, Xva, Cva = X[tr].to(dev), C[tr].to(dev), X[va].to(dev), C[va].to(dev)

V = P + 2
if a.model == "gpt2":
    model = base_models.GPT2(n_layer=a.n_layer, d=a.d, nh=4, block_size=4, vocab=V, dropout=0.0)
else:
    cfg = bdh.BDHConfig(n_layer=a.n_layer, n_embd=a.d, n_head=4, mlp_internal_dim_multiplier=a.mult,
                        dropout=0.0, vocab_size=V)
    model = (BDHCode if a.model == "bdh" else BDHEq8)(cfg)
model.to(dev)
opt = make_opt(model, a.lr, a.wd, betas=(0.9, 0.98))
scaler = make_scaler(dev)


def run(x):
    with autocast(dev):
        logits, _ = model(x)
    return logits[:, -1, :P].float()


@torch.no_grad()
def acc_loss(x, c):
    model.eval()
    out = [run(x[k:k + 4096]) for k in range(0, len(x), 4096)]
    model.train()
    lg = torch.cat(out)
    return (lg.argmax(-1) == c).float().mean().item(), F.cross_entropy(lg, c).item()


log = {"args": vars(a), "params": n_params(model), "env": env_info(dev), "n_train": n_tr, "n_val": len(va),
       "curve": [], "step_train99": None, "step_val99": None}
print(f"{a.tag}: params={log['params']} train={n_tr} val={len(va)} on {dev}", flush=True)
gen = torch.Generator(device=dev).manual_seed(a.seed)
timer = Timer(dev)
for step in range(a.steps + 1):
    if step % a.eval_every == 0 or step == a.steps:
        tra, trl = acc_loss(Xtr, Ctr)
        vaa, val = acc_loss(Xva, Cva)
        wn = torch.sqrt(sum((q.float() ** 2).sum() for q in model.parameters())).item()
        point = {"step": step, "train_acc": tra, "val_acc": vaa, "train_loss": trl, "val_loss": val,
                 "param_norm": wn, "train_time_s": timer.total}
        if a.model.startswith("bdh") and step % (a.eval_every * 5) == 0:  # sparsity over training (validation inputs)
            model.eval()
            model.stats = []
            with torch.no_grad():
                run(Xva[:512])
            point["xy_active"] = [s["xy_active"] for s in model.stats]
            point["x_active"] = [s["x_active"] for s in model.stats]
            model.stats = None
            model.train()
        log["curve"].append(point)
        if log["step_train99"] is None and tra >= 0.99:
            log["step_train99"] = step
        if log["step_val99"] is None and vaa >= 0.99:
            log["step_val99"] = step
        if step % (a.eval_every * 20) == 0:
            print(f"{a.tag} step {step} train {tra:.3f} val {vaa:.3f} |w| {wn:.1f}", flush=True)
        if a.stop_after_grok and log["step_val99"] is not None and step - log["step_val99"] >= a.stop_after_grok:
            break
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
    with timer:
        idx = torch.randint(0, n_tr, (min(a.batch, n_tr),), device=dev, generator=gen)
        loss = F.cross_entropy(run(Xtr[idx]), Ctr[idx])
        scaler.scale(loss).backward()
        opt_step(model, opt, scaler, 0)

log["steps_done"] = step
log["train_time_s"] = timer.total
if a.model.startswith("bdh"):
    model.eval()
    model.stats = []
    with torch.no_grad():
        run(Xva[:1024])
    log["sparsity"] = model.stats
log["grok_gap"] = (log["step_val99"] - log["step_train99"]) if log["step_val99"] is not None and \
    log["step_train99"] is not None else None
print(f"{a.tag} DONE train99@{log['step_train99']} val99@{log['step_val99']} gap={log['grok_gap']}", flush=True)
save_json(log, a.out, f"{a.tag}.json")
