"""Grokking and in-context learning on modular arithmetic (after He, Doshi, Das, Gromov 2024, arXiv:2406.02550),
with data-distribution variants (after Chan et al. 2022, arXiv:2205.05055). BDH vs GPT-2 with RoPE.

Tasks: z = a*x + b*y mod p (p = 29), one task = one pair (a, b), 841 in total. A sequence holds K examples
(x, y, z) of one task: tokens x1 y1 z1 x2 y2 z2 ... ; the model predicts every z from x, y and the earlier examples.
No token says which task it is, so the task can only be inferred from the examples (in-context).

Splits (fixed, seed 0): 20% of the 841 input pairs (x, y) are held out; 64 tasks are held out (OOD).
  train  sequences of the n_task pre-training tasks, inputs from the 80% of pairs
  ID     pre-training tasks, held-out inputs      -> generalisation within known tasks (where grokking shows)
  OOD    held-out tasks, held-out inputs           -> only solvable by in-context learning
Pre-training task sets are nested prefixes of one shuffled list, so n_task=64 contains the 16 of n_task=16.

Data-distribution variants (E3):
  --zipf A    task frequency ~ 1/rank^A among the pre-training tasks (0 = uniform)
  --purity P  each context example belongs to the sequence's task with probability P, otherwise to a random other
              pre-training task (P < 1: noisy contexts); the loss is computed only on clean examples
  --nonbursty F  a fraction F of the training sequences is "non-bursty" (Chan et al.): every context example comes
              from another pre-training task, only the query belongs to the sequence's task, loss on the query only.
              Such a query can only be answered from the weights (e.g. frequent tasks under --zipf).

Training sampler (--sampler):
  he   (default) as in He et al. App. D, without which their models plateau at loss ~3: pre-training tasks are drawn
       in fours by the "rectangular rule" (a,b), (a+da,b), (a,b+db), (a+da,b+db), and every batch is balanced and
       aligned: each task appears equally often and all tasks of a batch share the same input sequences (x, y).
       Requires --zipf 0, --purity 1, --nonbursty 0 and n_task % 4 == 0.
  iid  every sequence draws its task and inputs independently (used by the first E2/E3 runs, which did not learn).

In-weights vs in-context probes (every run, during training and at the end):
  iwl          known tasks, context from OTHER tasks (mismatched): accuracy of the query = knowledge in the weights
               (chance = 1/29); at the end also on held-out inputs and, for the 10% most / 90% least frequent tasks
  ablation     the memory read (BDH rho / GPT-2 attention) switched off, on known (ID) and new (OOD) tasks

Reproducibility: seeded, deterministic kernels; resume checkpoints every 10 min and on SLURM signals hold the weights,
optimiser, loss scaler and every RNG state, so an interrupted run ends exactly as an uninterrupted one. The full final
state is kept in BDH_CKPT/final/<tag>.pt.

usage: python gpu/modular_icl.py --model bdh --n_task 64 --n_layer 2 --steps 50000 --tag bdh_t64_L2
"""
import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import Timer, device, env_info, lr_at, make_opt, n_params, opt_step, save_json, seed_all  # noqa: E402
from icl_models import GPT2RoPE  # noqa: E402
from lm_models import BDHCode, bdh  # noqa: E402
from resume import Resumer, rng_state, set_rng_state  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["bdh", "gpt2"])
p.add_argument("--n_task", type=int, default=64)
p.add_argument("--n_layer", type=int, default=2)
p.add_argument("--p", type=int, default=29)
p.add_argument("--K", type=int, default=32, help="examples per sequence")
p.add_argument("--d", type=int, default=128, help="model width")
p.add_argument("--mult", type=int, default=16, help="BDH neuron multiplier")
p.add_argument("--precision", default="fp32", choices=["fp32", "amp"], help="amp: fp16 + loss scaling on Turing")
p.add_argument("--n_ood", type=int, default=64, help="held-out (OOD) tasks")
p.add_argument("--zipf", type=float, default=0.0)
p.add_argument("--purity", type=float, default=1.0)
p.add_argument("--nonbursty", type=float, default=0.0)
p.add_argument("--sampler", default="he", choices=["he", "iid"])
p.add_argument("--steps", type=int, default=50000)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--accum", type=int, default=1, help="micro-batches per step (same batch, less memory)")
p.add_argument("--lr", type=float, default=1.5e-4)
p.add_argument("--wd", type=float, default=2.0)
p.add_argument("--beta2", type=float, default=0.98)
p.add_argument("--warmup", type=float, default=0.05)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--eval_every", type=int, default=500)
p.add_argument("--eval_seqs", type=int, default=512)
p.add_argument("--ckpt_every_min", type=float, default=10)
p.add_argument("--tag", default=None)
p.add_argument("--out", default="modular")
a = p.parse_args()
a.tag = a.tag or f"{a.model}_t{a.n_task}_L{a.n_layer}_seed{a.seed}"
common.set_precision(a.precision)
dev = device()
seed_all(a.seed)
P, K, D = a.p, a.K, a.d

# ---------------- fixed splits ----------------
g0 = torch.Generator().manual_seed(0)
pairs = torch.stack(torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij"), -1).view(-1, 2)  # (p*p, 2)
perm = torch.randperm(P * P, generator=g0)
n_hold = int(0.2 * P * P)
pair_test, pair_train = pairs[perm[:n_hold]].to(dev), pairs[perm[n_hold:]].to(dev)
tasks = pairs[torch.randperm(P * P, generator=g0)]          # (a, b) in a fixed random order
tasks_ood = tasks[-a.n_ood:].to(dev)
assert a.n_task <= P * P - a.n_ood
if a.sampler == "iid":
    tasks_pre = tasks[:a.n_task].to(dev)
else:  # rectangular rule; one fixed sequence of rectangles (seed 0), so smaller task sets are prefixes of larger
    assert a.zipf == 0 and a.purity == 1 and a.nonbursty == 0 and a.n_task % 4 == 0
    used, rect = {tuple(t) for t in tasks[-a.n_ood:].tolist()}, []
    while len(rect) < a.n_task:
        a0, b0, da, db = torch.randint(0, P, (4,), generator=g0).tolist()
        if da == 0 or db == 0:
            continue
        c = [(a0, b0), ((a0 + da) % P, b0), (a0, (b0 + db) % P), ((a0 + da) % P, (b0 + db) % P)]
        if any(t in used for t in c):
            continue
        used.update(c)
        rect += c
    tasks_pre = torch.tensor(rect, dtype=torch.long).to(dev)
w = 1.0 / torch.arange(1, a.n_task + 1, dtype=torch.float) ** a.zipf
task_prob = (w / w.sum()).to(dev)


def batch(task_set, pair_set, B, gen, probs=None, purity=1.0, mismatch=0.0):
    """tokens (B, 3K), targets z (B, K), clean mask (B, K).
    mismatch: fraction of sequences whose context examples all come from other tasks (drawn from tasks_pre);
    in those only the query (last example) counts."""
    if probs is None:
        ti = torch.randint(0, len(task_set), (B,), device=dev, generator=gen)
    else:
        ti = torch.multinomial(probs, B, replacement=True, generator=gen)
    ab = task_set[ti][:, None, :].expand(B, K, 2)
    clean = torch.ones(B, K, dtype=torch.bool, device=dev)
    if purity < 1.0:
        clean = torch.rand(B, K, device=dev, generator=gen) < purity
        clean[:, -1] = True  # the last example (the query) always belongs to the task
        other = task_set[torch.randint(0, len(task_set), (B, K), device=dev, generator=gen)]
        ab = torch.where(clean[..., None], ab, other)
    if mismatch > 0:
        m = torch.rand(B, device=dev, generator=gen) < mismatch
        oi = torch.randint(0, len(tasks_pre) - 1, (B, K), device=dev, generator=gen)
        same = (tasks_pre[oi] == task_set[ti][:, None, :]).all(-1)       # never the query's own task
        oi = torch.where(same, oi + 1, oi)
        mm = m[:, None].expand(B, K).clone()
        mm[:, -1] = False
        ab = torch.where(mm[..., None], tasks_pre[oi], ab)
        clean = clean & ~mm
    xy = pair_set[torch.randint(0, len(pair_set), (B, K), device=dev, generator=gen)]
    z = (ab[..., 0] * xy[..., 0] + ab[..., 1] * xy[..., 1]) % P
    tok = torch.stack([xy[..., 0], xy[..., 1], z], -1).view(B, 3 * K)
    return tok, z, clean


class Model(nn.Module):
    def __init__(self, kind, n_layer):
        super().__init__()
        self.emb = nn.Embedding(P, D)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.in_ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        if kind == "bdh":
            self.core = BDHCode(bdh.BDHConfig(n_layer=n_layer, n_embd=D, n_head=4, mlp_internal_dim_multiplier=a.mult,
                                              dropout=0.0, vocab_size=P))
            self.core.embed, self.core.lm_head = None, None
        else:
            self.core = GPT2RoPE(n_layer=n_layer, d=D, nh=4, dropout=0.0)
        self.head = nn.Linear(D, P)
        self.kind = kind

    def set_ablate(self, on):
        if self.kind == "bdh":
            self.core.ablate_memory = on
        else:
            self.core.set_ablate(on)

    def forward(self, tok):  # -> logits for z_i, read at the position of y_i: (B, K, P)
        with common.autocast(tok.device):
            h = self.core.forward_embeds(self.in_ln(self.emb(tok)))
            return self.head(h[:, 1::3]).float()


def balanced_batch(step, gen):
    """He et al.: T tasks per batch (all of them if n_task <= B, else the next block of a per-epoch permutation),
    each with the same S = B / T input sequences."""
    T = min(a.n_task, a.batch)
    assert a.batch % T == 0 and a.n_task % T == 0, "batch and n_task must divide one another"
    S, per_epoch = a.batch // T, a.n_task // T
    ep, blk = divmod(step, per_epoch)
    order = torch.randperm(a.n_task, generator=torch.Generator().manual_seed(1000 * a.seed + ep)).to(dev)
    ti = order[blk * T:(blk + 1) * T]
    xy = pair_train[torch.randint(0, len(pair_train), (S, K), device=dev, generator=gen)]
    ab = tasks_pre[ti][:, None, None, :].expand(T, S, K, 2).reshape(a.batch, K, 2)
    xy = xy[None].expand(T, S, K, 2).reshape(a.batch, K, 2)
    z = (ab[..., 0] * xy[..., 0] + ab[..., 1] * xy[..., 1]) % P
    tok = torch.stack([xy[..., 0], xy[..., 1], z], -1).view(a.batch, 3 * K)
    return tok, z, torch.ones_like(z, dtype=torch.bool)


model = Model(a.model, a.n_layer).to(dev)
opt = make_opt(model, a.lr, a.wd, betas=(0.9, a.beta2))
scaler = common.make_scaler(dev)
warm = int(a.warmup * a.steps)


@torch.no_grad()
def evaluate(task_set, pair_set, seed, ablate=False, mismatch=False):
    model.eval()
    model.set_ablate(ablate)
    gen = torch.Generator(device=dev).manual_seed(seed)
    ok = torch.zeros(K, device=dev)
    for i in range(0, a.eval_seqs, 256):
        tok, z, _ = batch(task_set, pair_set, min(256, a.eval_seqs - i), gen, mismatch=1.0 if mismatch else 0.0)
        ok += (model(tok).argmax(-1) == z).float().sum(0)
    model.set_ablate(False)
    model.train()
    acc = (ok / a.eval_seqs).tolist()           # accuracy by position = number of earlier examples
    return {"last": acc[-1], "late": sum(acc[16:]) / len(acc[16:]), "by_pos": acc}


def sparsity():
    if a.model != "bdh":
        return None
    model.eval()
    model.core.stats = []
    with torch.no_grad():
        model(batch(tasks_ood, pair_test, 64, torch.Generator(device=dev).manual_seed(5))[0])
    s = [x["xy_active"] for x in model.core.stats]
    model.core.stats = None
    model.train()
    return s


log = {"args": vars(a), "params": n_params(model), "env": env_info(dev), "curve": [],
       "n_pairs_train": len(pair_train), "n_pairs_test": len(pair_test)}
timer, t0 = Timer(dev), time.time()
gen = torch.Generator(device=dev).manual_seed(a.seed + 3)
start, run_loss = 0, []
res = Resumer(a.tag, a.ckpt_every_min, enabled=a.ckpt_every_min > 0)
st = res.load()
if st:
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    if "scaler" in st:
        scaler.load_state_dict(st["scaler"])
    set_rng_state(st["rng"], gen)
    log, start, run_loss, timer.total = st["log"], st["step"], st["run_loss"], st["train_time_s"]
    log.setdefault("resumed_at", []).append(start)
print(f"{a.tag}: {a.model} L={a.n_layer} params={log['params'] / 1e6:.2f}M n_task={a.n_task} zipf={a.zipf} "
      f"purity={a.purity} sampler={a.sampler} B={a.batch} lr={a.lr:g} wd={a.wd:g} on {dev}" + (f", resumed at {start}" if start else ""), flush=True)
step = start
for step in range(start, a.steps + 1):
    if res.due():
        res.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng_state(gen), "log": log,
                  "step": step, "run_loss": run_loss, "train_time_s": timer.total, "scaler": scaler.state_dict()})
        if res.stop:
            sys.exit(0)
    if (step % a.eval_every == 0 or step == a.steps) and not (log["curve"] and log["curve"][-1]["step"] == step):
        tr = evaluate(tasks_pre, pair_train, 101)
        idd = evaluate(tasks_pre, pair_test, 102)
        ood = evaluate(tasks_ood, pair_test, 103)
        iwl = evaluate(tasks_pre, pair_train, 104, mismatch=True)
        pt = {"step": step, "train": tr["late"], "id": idd["late"], "ood": ood["late"], "iwl": iwl["last"],
              "train_loss": sum(run_loss) / len(run_loss) if run_loss else None, "train_time_s": timer.total,
              "param_norm": torch.sqrt(sum((q.float() ** 2).sum() for q in model.parameters())).item()}
        if step % (a.eval_every * 10) == 0:
            pt["xy_active"] = sparsity()
        log["curve"].append(pt)
        if step % (a.eval_every * 10) == 0:
            print(f"{a.tag} step {step} train {tr['late']:.3f} ID {idd['late']:.3f} OOD {ood['late']:.3f} "
                  f"IWL {iwl['last']:.3f} "
                  f"loss {pt['train_loss']} t={timer.total / 60:.1f}min", flush=True)
        run_loss = []
    if step == a.steps:
        break
    for gr in opt.param_groups:
        gr["lr"] = lr_at(step, a.steps, a.lr, warm)
    with timer:
        if a.sampler == "he":
            tok, z, clean = balanced_batch(step, gen)
        else:
            tok, z, clean = batch(tasks_pre, pair_train, a.batch, gen, task_prob if a.zipf else None, a.purity,
                                  a.nonbursty)
        loss = 0.0
        for tk, zz, cl in zip(tok.chunk(a.accum), z.chunk(a.accum), clean.chunk(a.accum)):
            part = F.cross_entropy(model(tk)[cl], zz[cl]) * cl.sum() / clean.sum()
            scaler.scale(part).backward()
            loss = loss + part.detach()
        opt_step(model, opt, scaler, 1.0)
    lv = loss.item()
    if math.isfinite(lv):
        run_loss.append(lv)


def first(key, thr):
    return next((c["step"] for c in log["curve"] if c[key] >= thr), None)


log["steps_done"] = step
log["train_time_s"] = timer.total
log["wall_s"] = time.time() - t0
if dev.type == "cuda":
    log["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
a.eval_seqs = 2048
log["final"] = {"train": evaluate(tasks_pre, pair_train, 201), "id": evaluate(tasks_pre, pair_test, 202),
                "ood": evaluate(tasks_ood, pair_test, 203),
                "ood_ablation": evaluate(tasks_ood, pair_test, 204, ablate=True)["late"],
                "id_ablation": evaluate(tasks_pre, pair_test, 205, ablate=True)["late"],
                "train_ablation": evaluate(tasks_pre, pair_train, 206, ablate=True)["late"],
                "iwl_train_pairs": evaluate(tasks_pre, pair_train, 207, mismatch=True)["last"],
                "iwl_test_pairs": evaluate(tasks_pre, pair_test, 208, mismatch=True)["last"]}
nf = max(1, a.n_task // 10)  # the most frequent 10% of tasks under --zipf (task ranks = order in tasks_pre)
for name, ts in (("frequent", tasks_pre[:nf]), ("rare", tasks_pre[nf:])):
    if len(ts):
        log["final"][f"icl_{name}"] = evaluate(ts, pair_test, 209)["late"]
        log["final"][f"iwl_{name}"] = evaluate(ts, pair_train, 210, mismatch=True)["last"]
log["milestones"] = {f"{k}_{int(100 * t)}": first(k, t) for k in ("train", "id", "ood", "iwl") for t in (0.5, 0.9, 0.99)}
peak = max(log["curve"], key=lambda c: c["ood"])
log["ood_peak"] = {"step": peak["step"], "acc": peak["ood"]}
log["sparsity_final"] = sparsity()
print(f"{a.tag} FINAL train {log['final']['train']['late']:.3f} ID {log['final']['id']['late']:.3f} "
      f"OOD {log['final']['ood']['late']:.3f} (peak {peak['ood']:.3f} @ {peak['step']}) "
      f"IWL {log['final']['iwl_train_pairs']:.3f} ablation OOD {log['final']['ood_ablation']:.3f} "
      f"ID {log['final']['id_ablation']:.3f} | {log['milestones']}", flush=True)
save_json(log, a.out, f"{a.tag}.json")
res.finish({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state(gen),
            "log": log, "step": step, "run_loss": run_loss, "train_time_s": timer.total, "args": vars(a)})
