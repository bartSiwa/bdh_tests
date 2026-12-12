"""Knowledge in the weights vs knowledge from the context: named operations and rules inferred from examples.
BDH vs GPT-2 with RoPE, modular arithmetic mod p (p = 29).

Every example is two tokens: a query token q = (x, y, op) (one token: the sum of three embeddings) and the answer z.
A sequence holds K examples q1 z1 q2 z2 ... ; the model predicts every z at the position of its query.

  op = "+"   z = x + y        (named: the answer follows from the query alone -> can only come from the weights)
  op = "x"   z = x * y        (named)
  op = "?"   z = alpha*(x + y) + beta*(x * y) mod p, with one rule (alpha, beta) for the whole sequence; the rule is
             never shown, so it must be inferred from the earlier examples (in-context learning). The two named
             operations are the special cases (1, 0) and (0, 1) of this family.

Rules (fixed, seed 0): 64 held-out rules (OOD) including (1, 1) = x + y + x*y = (x+1)(y+1) - 1; (1, 0) and (0, 1)
never appear as "?" rules; --n_rule pre-training rules are chosen by the rectangular rule of He et al. (App. D).
Inputs: 20% of the (x, y) pairs are held out (test inputs).

Training batch = --batch rule sequences (balanced and aligned as in He et al.: every rule equally often, all rules of
a batch share the same inputs) + --extra sequences that depend on --variant:
  A  named sequences: every example is "+" or "x" (random per example) -> the model learns the operations by name
  B  more rule sequences (random rule per sequence) -> same amount of data, but the named operations are never seen
Comparing A and B on held-out rules tells whether knowing the operations (weights) helps inferring rules (context).

Measures (accuracy, at every evaluation and in detail at the end, by position = number of earlier examples):
  named         named sequences on test inputs (variant B never saw these tokens: a control); named_train on
                training inputs (memorised) - test inputs need the operation itself (grokking, as in E1)
  train/id/ood  "?" sequences: training rules on training / test inputs, held-out rules on test inputs
  r11           the rule (1, 1) on test inputs
  named_in_ctx  context of a held-out "?" rule, last query named: can the model ignore the context and use the weights?
  ablation      the memory read switched off (BDH rho read / GPT-2 attention to other positions)
Note: BDH attends strictly to earlier positions and its y-path is driven by that read, so BDH cannot compute anything
at position 0 or with the read ablated; GPT-2 can (its MLP sees the token itself).

Reproducibility: seeded, deterministic kernels; resume checkpoints (every 10 min and on SLURM signals) hold weights,
optimiser, loss scaler and every RNG state, so an interrupted run ends exactly as an uninterrupted one; the full final
state is kept in BDH_CKPT/final/<tag>.pt.

usage: python gpu/compose_icl.py --model gpt2 --variant A --d 512 --n_layer 4 --tag gpt2_A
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
p.add_argument("--variant", required=True, choices=["A", "B"])
p.add_argument("--n_rule", type=int, default=512)
p.add_argument("--n_ood", type=int, default=64)
p.add_argument("--n_layer", type=int, default=4)
p.add_argument("--d", type=int, default=512)
p.add_argument("--mult", type=int, default=16, help="BDH neuron multiplier")
p.add_argument("--p", type=int, default=29)
p.add_argument("--K", type=int, default=32, help="examples per sequence")
p.add_argument("--steps", type=int, default=200000)
p.add_argument("--batch", type=int, default=1024, help="rule sequences per step")
p.add_argument("--extra", type=int, default=256, help="named (A) or extra rule (B) sequences per step")
p.add_argument("--accum", type=int, default=1, help="micro-batches per step (same batch, less memory)")
p.add_argument("--ckpt_layers", action="store_true", help="BDH: recompute layer activations (less memory)")
p.add_argument("--lr", type=float, default=1.5e-4)
p.add_argument("--wd", type=float, default=2.0)
p.add_argument("--beta2", type=float, default=0.98)
p.add_argument("--warmup", type=float, default=0.05)
p.add_argument("--precision", default="amp", choices=["fp32", "amp"])
p.add_argument("--seed", type=int, default=1)
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_seqs", type=int, default=512)
p.add_argument("--ckpt_every_min", type=float, default=10)
p.add_argument("--tag", default=None)
p.add_argument("--out", default="compose")
a = p.parse_args()
a.tag = a.tag or f"{a.model}_{a.variant}_seed{a.seed}"
common.set_precision(a.precision)
dev = device()
seed_all(a.seed)
P, K, D = a.p, a.K, a.d
PLUS, TIMES, UNK = 0, 1, 2

# ---------------- fixed splits (seed 0) ----------------
g0 = torch.Generator().manual_seed(0)
pairs = torch.stack(torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij"), -1).view(-1, 2)
perm = torch.randperm(P * P, generator=g0)
n_hold = int(0.2 * P * P)
pair_test, pair_train = pairs[perm[:n_hold]].to(dev), pairs[perm[n_hold:]].to(dev)
named_rules = {(1, 0), (0, 1)}
cand = [tuple(r) for r in pairs[torch.randperm(P * P, generator=g0)].tolist() if tuple(r) not in named_rules
        and tuple(r) != (1, 1)]
ood = [(1, 1)] + cand[:a.n_ood - 1]
rules_ood = torch.tensor(ood[1:], dtype=torch.long, device=dev)       # held-out rules other than (1, 1)
rule_11 = torch.tensor([[1, 1]], dtype=torch.long, device=dev)
used, rect = set(ood) | named_rules, []
while len(rect) < a.n_rule:                                           # rectangular rule (He et al.)
    a0, b0, da, db = torch.randint(0, P, (4,), generator=g0).tolist()
    if da == 0 or db == 0:
        continue
    c = [(a0, b0), ((a0 + da) % P, b0), (a0, (b0 + db) % P), ((a0 + da) % P, (b0 + db) % P)]
    if any(t in used for t in c):
        continue
    used.update(c)
    rect += c
rules_pre = torch.tensor(rect[:a.n_rule], dtype=torch.long, device=dev)


def answer(xy, op, ab):
    """z for inputs xy (..., 2), operation op (...), rule ab (..., 2) (used where op == UNK)."""
    s, m = (xy[..., 0] + xy[..., 1]) % P, (xy[..., 0] * xy[..., 1]) % P
    rule = (ab[..., 0] * s + ab[..., 1] * m) % P
    return torch.where(op == PLUS, s, torch.where(op == TIMES, m, rule))


def rule_seqs(rule_set, pair_set, B, gen, ti=None):
    """B "?" sequences: (xy (B, K, 2), op (B, K), ab (B, K, 2))."""
    if ti is None:
        ti = torch.randint(0, len(rule_set), (B,), device=dev, generator=gen)
    ab = rule_set[ti][:, None, :].expand(B, K, 2)
    xy = pair_set[torch.randint(0, len(pair_set), (B, K), device=dev, generator=gen)]
    return xy, torch.full((B, K), UNK, device=dev), ab


def named_seqs(pair_set, B, gen):
    xy = pair_set[torch.randint(0, len(pair_set), (B, K), device=dev, generator=gen)]
    op = torch.randint(0, 2, (B, K), device=dev, generator=gen)
    return xy, op, torch.zeros(B, K, 2, dtype=torch.long, device=dev)


def balanced_rule_seqs(step, gen):
    """He et al.: T rules per batch (all if n_rule <= batch), each with the same S = batch / T input sequences."""
    T = min(a.n_rule, a.batch)
    assert a.batch % T == 0 and a.n_rule % T == 0
    S, per_epoch = a.batch // T, a.n_rule // T
    ep, blk = divmod(step, per_epoch)
    order = torch.randperm(a.n_rule, generator=torch.Generator().manual_seed(1000 * a.seed + ep)).to(dev)
    ti = order[blk * T:(blk + 1) * T]
    xy = pair_train[torch.randint(0, len(pair_train), (S, K), device=dev, generator=gen)]
    xy = xy[None].expand(T, S, K, 2).reshape(a.batch, K, 2)
    ab = rules_pre[ti][:, None, None, :].expand(T, S, K, 2).reshape(a.batch, K, 2)
    return xy, torch.full((a.batch, K), UNK, device=dev), ab


def cat(*parts):
    return tuple(torch.cat(t) for t in zip(*parts))


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.ex, self.ey, self.eop, self.ez = nn.Embedding(P, D), nn.Embedding(P, D), nn.Embedding(3, D), \
            nn.Embedding(P, D)
        for e in (self.ex, self.ey, self.eop, self.ez):
            nn.init.normal_(e.weight, std=0.02)
        self.in_ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        if kind == "bdh":
            self.core = BDHCode(bdh.BDHConfig(n_layer=a.n_layer, n_embd=D, n_head=4, mlp_internal_dim_multiplier=a.mult,
                                              dropout=0.0, vocab_size=P))
            self.core.embed, self.core.lm_head = None, None
            self.core.use_ckpt = a.ckpt_layers
        else:
            self.core = GPT2RoPE(n_layer=a.n_layer, d=D, nh=4, dropout=0.0)
        self.head = nn.Linear(D, P)
        self.kind = kind

    def set_ablate(self, on):
        if self.kind == "bdh":
            self.core.ablate_memory = on
        else:
            self.core.set_ablate(on)

    def forward(self, xy, op, z):  # -> logits for every z at its query position: (B, K, P)
        q = self.ex(xy[..., 0]) + self.ey(xy[..., 1]) + self.eop(op)
        e = torch.stack([q, self.ez(z)], 2).flatten(1, 2)              # q1 z1 q2 z2 ...
        with common.autocast(xy.device):
            h = self.core.forward_embeds(self.in_ln(e))
            return self.head(h[:, 0::2]).float()


model = Model(a.model).to(dev)
opt = make_opt(model, a.lr, a.wd, betas=(0.9, a.beta2))
scaler = common.make_scaler(dev)
warm = int(a.warmup * a.steps)


@torch.no_grad()
def evaluate(kind, seed, ablate=False, rule_set=None, pair_set=pair_test):
    model.eval()
    model.set_ablate(ablate)
    gen = torch.Generator(device=dev).manual_seed(seed)
    ok = torch.zeros(K, device=dev)
    for i in range(0, a.eval_seqs, 256):
        B = min(256, a.eval_seqs - i)
        if kind == "named":
            xy, op, ab = named_seqs(pair_set, B, gen)
        else:
            xy, op, ab = rule_seqs(rule_set, pair_set, B, gen)
            if kind == "named_in_ctx":                                  # last query: a named operation
                op = op.clone()
                op[:, -1] = torch.randint(0, 2, (B,), device=dev, generator=gen)
        z = answer(xy, op, ab)
        ok += (model(xy, op, z).argmax(-1) == z).float().sum(0)
    model.set_ablate(False)
    model.train()
    acc = (ok / a.eval_seqs).tolist()
    return {"last": acc[-1], "late": sum(acc[16:]) / len(acc[16:]), "by_pos": acc}


def sparsity():
    if a.model != "bdh":
        return None
    model.eval()
    model.core.stats = []
    with torch.no_grad():
        xy, op, ab = rule_seqs(rules_ood, pair_test, 64, torch.Generator(device=dev).manual_seed(5))
        model(xy, op, answer(xy, op, ab))
    s = [x["xy_active"] for x in model.core.stats]
    model.core.stats = None
    model.train()
    return s


log = {"args": vars(a), "params": n_params(model), "env": env_info(dev), "curve": [],
       "ood_rules": ood, "n_pairs_train": len(pair_train), "n_pairs_test": len(pair_test)}
timer, t0 = Timer(dev), time.time()
gen = torch.Generator(device=dev).manual_seed(a.seed + 3)
start, run_loss = 0, []
res = Resumer(a.tag, a.ckpt_every_min, enabled=a.ckpt_every_min > 0)
st = res.load()
if st:
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    scaler.load_state_dict(st["scaler"])
    set_rng_state(st["rng"], gen)
    log, start, run_loss, timer.total = st["log"], st["step"], st["run_loss"], st["train_time_s"]
    log.setdefault("resumed_at", []).append(start)
print(f"{a.tag}: {a.model} variant {a.variant} L={a.n_layer} d={D} params={log['params'] / 1e6:.2f}M "
      f"rules {a.n_rule} B={a.batch}+{a.extra} lr={a.lr:g} wd={a.wd:g} on {dev}"
      + (f", resumed at {start}" if start else ""), flush=True)


def state(step):
    return {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state(gen),
            "log": log, "step": step, "run_loss": run_loss, "train_time_s": timer.total, "args": vars(a)}


step = start
for step in range(start, a.steps + 1):
    if res.due():
        res.save(state(step))
        if res.stop:
            sys.exit(0)
    if (step % a.eval_every == 0 or step == a.steps) and not (log["curve"] and log["curve"][-1]["step"] == step):
        pt = {"step": step,
              "train": evaluate("rule", 101, rule_set=rules_pre, pair_set=pair_train)["late"],
              "id": evaluate("rule", 102, rule_set=rules_pre, pair_set=pair_test)["late"],
              "ood": evaluate("rule", 103, rule_set=rules_ood, pair_set=pair_test)["late"],
              "r11": evaluate("rule", 104, rule_set=rule_11, pair_set=pair_test)["late"],
              "named": evaluate("named", 105)["late"],
              "named_train": evaluate("named", 106, pair_set=pair_train)["late"],
              "train_loss": sum(run_loss) / len(run_loss) if run_loss else None, "train_time_s": timer.total,
              "param_norm": torch.sqrt(sum((q.float() ** 2).sum() for q in model.parameters())).item()}
        if step % (a.eval_every * 10) == 0:
            pt["xy_active"] = sparsity()
            print(f"{a.tag} step {step} named {pt['named']:.3f} train {pt['train']:.3f} ID {pt['id']:.3f} "
                  f"OOD {pt['ood']:.3f} r11 {pt['r11']:.3f} loss {pt['train_loss']} t={timer.total / 60:.1f}min",
                  flush=True)
        log["curve"].append(pt)
        run_loss = []
    if step == a.steps:
        break
    for gr in opt.param_groups:
        gr["lr"] = lr_at(step, a.steps, a.lr, warm)
    with timer:
        extra = named_seqs(pair_train, a.extra, gen) if a.variant == "A" else \
            rule_seqs(rules_pre, pair_train, a.extra, gen)
        xy, op, ab = cat(balanced_rule_seqs(step, gen), extra)
        z = answer(xy, op, ab)
        loss = 0.0
        for c_xy, c_op, c_z in zip(xy.chunk(a.accum), op.chunk(a.accum), z.chunk(a.accum)):
            part = F.cross_entropy(model(c_xy, c_op, c_z).flatten(0, 1), c_z.flatten()) * len(c_z) / len(z)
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
F_ = {"named": evaluate("named", 201),
      "named_train": evaluate("named", 209, pair_set=pair_train),
      "train": evaluate("rule", 202, rule_set=rules_pre, pair_set=pair_train),
      "id": evaluate("rule", 203, rule_set=rules_pre, pair_set=pair_test),
      "ood": evaluate("rule", 204, rule_set=rules_ood, pair_set=pair_test),
      "r11": evaluate("rule", 205, rule_set=rule_11, pair_set=pair_test),
      "named_in_ctx": evaluate("named_in_ctx", 206, rule_set=rules_ood, pair_set=pair_test)["last"],
      "named_ablation": evaluate("named", 207, ablate=True)["late"],
      "ood_ablation": evaluate("rule", 208, ablate=True, rule_set=rules_ood, pair_set=pair_test)["late"]}
log["final"] = F_
log["milestones"] = {f"{k}_{int(100 * t)}": first(k, t) for k in ("named", "named_train", "train", "id", "ood", "r11")
                     for t in (0.5, 0.9)}
log["sparsity_final"] = sparsity()
print(f"{a.tag} FINAL named {F_['named']['late']:.3f} train {F_['train']['late']:.3f} ID {F_['id']['late']:.3f} "
      f"OOD {F_['ood']['late']:.3f} r11 {F_['r11']['late']:.3f} named_in_ctx {F_['named_in_ctx']:.3f} "
      f"ablation named {F_['named_ablation']:.3f} OOD {F_['ood_ablation']:.3f} | {log['milestones']}", flush=True)
save_json(log, a.out, f"{a.tag}.json")
res.finish(state(step))
