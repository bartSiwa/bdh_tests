"""Writes the job queues of the GPU study (one command per line) to gpu/queues/<phase>.txt.

CURRENT PLAN = the small study (2 x RTX 2080 Ti, partition student), run with gpu/slurm/submit.sh:
  smoke       ~10 short jobs: does everything run, speed, memory, fp16 vs fp32 check       (qos test)
  text_hp     TinyStories bytes, BDH / BDH Eq.(8) / GPT-2 (~1.6M), 4 lr x 2 wd, 2000 steps  (24 jobs)
  text_hp_ext lr 8e-3 and 1.6e-2 for BDH Eq.(8) and GPT-2 (best lr was at the grid edge)     (8 jobs)
  text_main   best setting per model, 10000 steps, 3 seeds                                   (9 jobs)
  vis_hp      CIFAR-10, BDH-Vision / ViT (~0.8M), 4 lr x 2 wd, 20 epochs, 5k held-out val    (16 jobs)
  vis_main    best setting per model, 100 epochs, 3 seeds                                    (6 jobs)
  vis_eqtime  ViT trained as long (in time) as BDH-Vision                                    (1 job)
  text_eqtime GPT-2 trained as long (in time) as BDH, 3 seeds                                 (3 jobs)
  text_eqtime_lr  the same with lr 2e-3 and 4e-3 (lr was tuned on 2000 steps), seed 1         (2 jobs)
  usage: python gpu/plan.py text_hp && bash gpu/slurm/submit.sh gpu/queues/text_hp.txt
         python gpu/sweep.py pick lm --size xs --data tinystories     (after text_hp, before text_main)
         python gpu/sweep.py pick vision --vsize xs --data cifar10    (after vis_hp, before vis_main)

ICL on Omniglot (gpu/train_icl.py, gpu/icl_data.py), BDH vs GPT-2 with RoPE vs ProtoNet:
  icl_smoke   3 short jobs: data, speed, memory, the whole evaluation                     (qos quick, 01:00:00)
  icl_probe   does ICL emerge, and how fast: BDH and GPT-2, layouts pair and fused, 6000 steps (4 jobs)
  icl_hp      lr in {5e-4, 1e-3, 2e-3, 4e-3} x {BDH, GPT-2} x {pair, fused} + ProtoNet, 5000 steps (20 jobs)
              then: python3 gpu/sweep.py pick icl
  icl_main    the 5 variants x 3 seeds, 30000 steps, full test grid, ablation, weights saved (15 jobs)
  icl_hp_ext  BDH pair: lr 2.5e-4 and 1.25e-4 (its best lr, 5e-4, was at the lower edge)       (2 jobs)
  icl_main_fix  BDH pair, 3 seeds, with the lr chosen after icl_hp_ext; empty queue if unchanged (3 jobs)
  estimate_icl  projected hours from icl_smoke

The larger phases below (sizes s/m, several corpora, grokking) are kept for later.

usage: python gpu/plan.py PHASE          then: bash gpu/run_queue.sh gpu/queues/PHASE.txt
       python gpu/plan.py estimate       projected GPU hours of every phase, from the smoke runs

phases (in order; later ones need the earlier results):
  smoke      50-step / 1-epoch versions of every main configuration: crashes, memory, speed
  lm_hp      learning rate x weight decay x dropout grid, BDH / BDH Eq.(8) / GPT-2, size s, enwik8 (short budget)
  lm_main    tuned runs: sizes s and m, datasets enwik8 / text8 / wikitext103 / shakespeare, 3 or 2 seeds
  lm_eqtime  GPT-2 with the same training time as BDH (steps computed from measured speed)
  grok       grokking on modular arithmetic, 3 models x 3 operations x 2 data fractions x 3 seeds (+ wd 0 control)
  vis_hp     grid for BDH-Vision and ViT, size s, CIFAR-10 (validation = 5k images held out of train)
  vis_main   tuned runs: MNIST, Fashion, SVHN, CIFAR-10, CIFAR-100; size s 3 seeds; size m on CIFAR; causal BDH
  vis_eqtime ViT with the same training time as BDH-Vision
Modular arithmetic (grokking / ICL / data distribution), queues written by mod_phase():
  grok_e1    classic grokking (x + y) mod 97, BDH vs GPT-2, frac 0.3 / 0.5 (+ wd 0 control)
  mod_e2     ICL on a*x + b*y mod 29, i.i.d. sampler (did not learn: loss plateau)
  mod_e3     data distribution (Zipf, noisy, non-bursty), i.i.d. sampler (did not learn either)
  mod_e2s    E2 with the He et al. sampler: lr x wd scan, 512 tasks, depth 2, 20k steps
  mod_e2m    E2 main: 32 / 128 / 512 tasks x depth 2 / 4 at the best scan point (needs mod_e2s results)
  mod_he     He et al. at their scale, GPT-2 only (width 512, batch 1024, 200k steps), depth 2 and 4
  mod_bdh    BDH at the mod_he scale, depth 4, 512 tasks, 200k steps, lr 1.5e-4 and 5e-4
  comp       weights vs context (compose_icl.py): variants A (named + and x) / B, GPT-2 and BDH (2 learning rates)
  icl_long   Omniglot BDH pair, 60k steps, 3 learning rates
Edit the constants below to change budgets.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
QDIR = os.path.join(HERE, "queues")

LM_MODELS = ["bdh", "bdh_eq8", "gpt2"]
LM_DATA = ["enwik8", "text8", "wikitext103"]
LM_STEPS = {"s": 20000, "m": 30000}
LM_SEEDS = {"s": [1, 2, 3], "m": [1, 2]}
LM_HP_STEPS = 3000
# memory: BDH keeps (batch x heads x block x neurons) activations per layer -> checkpointing + micro-batches
LM_MEM = {"xs": "", "s": "--ckpt_layers --micro_batch 16", "m": "--ckpt_layers --micro_batch 8"}

VIS_DATA = {"mnist": 50, "fashion": 100, "svhn": 100, "cifar10": 200, "cifar100": 200}  # epochs
VIS_HP_EPOCHS = 30
VIS_MEM = {"xs": "", "s": "", "m": "--ckpt_layers"}

GROK_OPS = ["add", "div", "poly"]
GROK_FRACS = [0.3, 0.5]
GROK_SEEDS = [1, 2, 3]


def emit(args):
    """Runs `sweep.py emit ...` with this same Python; stops with an error instead of leaving an empty queue."""
    rc = os.system(f"cd {os.path.dirname(HERE)} && {sys.executable} {args}")
    if rc != 0:
        sys.exit(f"generating the queue failed (exit code {rc}): {args}")


def hp(kind_model, size, data):
    f = os.path.join(RES, "hp_best", f"{kind_model}_{size}_{data}.json")
    if not os.path.exists(f):
        sys.exit(f"missing {f}: run the sweep phase and `python3 gpu/sweep.py pick ...` first")
    return f"--hp gpu/results/hp_best/{kind_model}_{size}_{data}.json"


def lm_cmd(m, size, data, seed, steps, extra=""):
    tag = f"{m}_{size}_{data}_seed{seed}"
    return (f"python gpu/train_lm.py --model {m} --size {size} --data {data} --steps {steps} --seed {seed} "
            f"{hp(m, 's', 'enwik8')} {LM_MEM[size]} --tag {tag} {extra}").strip()


def vis_cmd(m, size, data, seed, epochs, extra="", tag=None):
    tag = tag or f"{m}_{size}_{data}_seed{seed}"
    hpm = "bdh" if m == "bdh_causal" else m
    return (f"python gpu/train_vision.py --model {m} --size {size} --data {data} --epochs {epochs} --seed {seed} "
            f"{hp(hpm, 's', 'cifar10')} {VIS_MEM[size]} --tag {tag} {extra}").strip()


def phase(name):
    L = []
    if name == "smoke":
        for m in LM_MODELS:
            for s in ("s", "m"):
                L.append(f"python gpu/train_lm.py --model {m} --size {s} --data enwik8 --steps 50 --eval_every 50 "
                         f"--eval_batches 2 --final_eval_batches 2 --long_ctx 2 {LM_MEM[s]} --out smoke --tag lm_{m}_{s}")
        for m in ("bdh", "vit", "bdh_causal"):
            for s in ("s", "m"):
                L.append(f"python gpu/train_vision.py --model {m} --size {s} --data cifar10 --epochs 1 {VIS_MEM[s]} "
                         f"--out smoke --tag vis_{m}_{s}")
        for m in LM_MODELS:
            L.append(f"python gpu/grokking.py --model {m} --steps 500 --eval_every 100 --out smoke --tag grok_{m}")
    elif name == "lm_hp":
        emit(f"gpu/sweep.py emit lm --models {' '.join(LM_MODELS)} "
                  f"--size s --data enwik8 --steps {LM_HP_STEPS} --extra '{LM_MEM['s']}' > {QDIR}/lm_hp.txt")
        return
    elif name == "lm_main":
        for size in ("s", "m"):
            for data in LM_DATA:
                for seed in LM_SEEDS[size]:
                    for m in LM_MODELS:
                        L.append(lm_cmd(m, size, data, seed, LM_STEPS[size]))
        for seed in (1, 2, 3):  # small corpus: the original CPU setting, now tuned and longer
            for m in LM_MODELS:
                L.append(lm_cmd(m, "xs", "shakespeare", seed, 5000, "--block 256 --batch 16"))
    elif name == "lm_eqtime":
        for f in sorted(glob.glob(os.path.join(RES, "lm", "bdh_*_seed1.json"))):
            r = json.load(open(f))
            if "bdh_eq8" in f or r.get("diverged"):
                continue
            ar = r["args"]
            g = os.path.join(RES, "lm", f"gpt2_{ar['size']}_{ar['data']}_seed1.json")
            if not os.path.exists(g):
                continue
            gr = json.load(open(g))
            steps = int(r["train_time_s"] / (gr["train_time_s"] / gr["steps_done"]))
            extra = "--block 256 --batch 16" if ar["size"] == "xs" else ""
            L.append(lm_cmd("gpt2", ar["size"], ar["data"], 1, steps, extra).replace(
                "_seed1", "_eqtime_seed1"))
    elif name == "grok":
        for op in GROK_OPS:
            for frac in GROK_FRACS:
                for seed in GROK_SEEDS:
                    for m in LM_MODELS:
                        L.append(f"python gpu/grokking.py --model {m} --op {op} --frac {frac} --seed {seed} "
                                 f"--tag {m}_{op}_frac{frac:g}_wd1_seed{seed}")
        for seed in GROK_SEEDS:  # control: without weight decay grokking is expected to be much slower or absent
            for m in LM_MODELS:
                L.append(f"python gpu/grokking.py --model {m} --op add --frac 0.3 --wd 0 --seed {seed} "
                         f"--tag {m}_add_frac0.3_wd0_seed{seed}")
    elif name == "vis_hp":
        emit(f"gpu/sweep.py emit vision --models bdh vit --vsize s "
                  f"--data cifar10 --epochs {VIS_HP_EPOCHS} > {QDIR}/vis_hp.txt")
        return
    elif name == "vis_main":
        for data, ep in VIS_DATA.items():
            for seed in (1, 2, 3):
                for m in ("bdh", "vit"):
                    L.append(vis_cmd(m, "s", data, seed, ep))
        for data in ("cifar10", "cifar100"):
            for m in ("bdh", "vit"):
                L.append(vis_cmd(m, "m", data, 1, 200))
        L.append(vis_cmd("bdh_causal", "s", "cifar10", 1, 200))
    elif name == "vis_eqtime":
        for f in sorted(glob.glob(os.path.join(RES, "vision", "bdh_*_seed1.json"))):
            r = json.load(open(f))
            ar = r["args"]
            v = os.path.join(RES, "vision", f"vit_{ar['size']}_{ar['data']}_seed1.json")
            if not os.path.exists(v):
                continue
            vr = json.load(open(v))
            ep = int(r["train_time_s"] / (vr["train_time_s"] / vr["epochs_done"]))
            L.append(vis_cmd("vit", ar["size"], ar["data"], 1, ep, tag=f"vit_{ar['size']}_{ar['data']}_eqtime_seed1"))
    else:
        sys.exit(f"unknown phase {name}")
    with open(os.path.join(QDIR, f"{name}.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


# ---------------- the small study ----------------
S_TEXT, S_LM_SIZE, S_BLOCK, S_BATCH = "tinystories", "xs", 256, 32
# Text in plain fp32: on the RTX 2080 Ti the smoke runs gave the same losses as fp16 but were ~1.7x faster
# (fp16 needs casts around the fp32 BDH attention). Vision stays in fp16 + loss scaling (faster there).
S_TEXT_PRECISION = "--precision fp32"
S_TEXT_HP_STEPS, S_TEXT_STEPS = 2000, 10000
S_VIS, S_VIS_SIZE, S_VIS_HP_EPOCHS, S_VIS_EPOCHS = "cifar10", "xs", 20, 100
S_SEEDS = [1, 2, 3]
SMALL = ("smoke", "text_hp", "text_hp_ext", "text_main", "text_eqtime", "text_eqtime_lr", "vis_hp", "vis_main", "vis_eqtime")


def small_phase(name):
    L = []
    lm = f"python gpu/train_lm.py --size {S_LM_SIZE} --data {S_TEXT} --block {S_BLOCK} --batch {S_BATCH}"
    vis = f"python gpu/train_vision.py --size {S_VIS_SIZE} --data {S_VIS}"
    if name == "smoke":
        L.append("python gpu/check_data.py")  # first: are the datasets where we expect them
        for m in LM_MODELS:  # speed + a short learning curve per model
            L.append(f"{lm} --model {m} --steps 300 --eval_every 100 --final_eval_batches 20 --out smoke "
                     f"--tag text_{m}")
        for m in ("bdh", "bdh_eq8"):  # the same runs in plain fp32: fp16 must give (almost) the same losses
            L.append(f"{lm} --model {m} --steps 300 --eval_every 100 --final_eval_batches 20 --precision fp32 "
                     f"--out smoke --tag text_{m}_fp32")
        for m in ("bdh", "vit"):
            L.append(f"{vis} --model {m} --epochs 2 --out smoke --tag vis_{m}")
        L.append(f"{vis} --model bdh --epochs 2 --precision fp32 --out smoke --tag vis_bdh_fp32")
    elif name == "text_hp":
        emit(f"gpu/sweep.py emit lm --grid small --models "
                  f"{' '.join(LM_MODELS)} --size {S_LM_SIZE} --data {S_TEXT} --steps {S_TEXT_HP_STEPS} "
                  f"--block {S_BLOCK} --batch {S_BATCH} --extra '{S_TEXT_PRECISION}' > {QDIR}/text_hp.txt")
        return
    elif name == "text_hp_ext":  # larger learning rates for the models whose best lr was at the top of the grid
        emit(f"gpu/sweep.py emit lm --grid small_ext --models bdh_eq8 gpt2 --size {S_LM_SIZE} --data {S_TEXT} "
             f"--steps {S_TEXT_HP_STEPS} --block {S_BLOCK} --batch {S_BATCH} --extra '{S_TEXT_PRECISION}' "
             f"> {QDIR}/text_hp_ext.txt")
        return
    elif name == "text_main":
        for seed in S_SEEDS:
            for m in LM_MODELS:
                L.append(f"{lm} --model {m} --steps {S_TEXT_STEPS} --seed {seed} {hp(m, S_LM_SIZE, S_TEXT)} "
                         f"{S_TEXT_PRECISION} --save --tag {m}_{S_LM_SIZE}_{S_TEXT}_seed{seed}")
    elif name == "vis_hp":
        emit(f"gpu/sweep.py emit vision --grid small --models bdh vit "
                  f"--vsize {S_VIS_SIZE} --data {S_VIS} --epochs {S_VIS_HP_EPOCHS} > {QDIR}/vis_hp.txt")
        return
    elif name == "vis_main":
        for seed in S_SEEDS:
            for m in ("bdh", "vit"):
                L.append(f"{vis} --model {m} --epochs {S_VIS_EPOCHS} --seed {seed} {hp(m, S_VIS_SIZE, S_VIS)} "
                         f"--save --tag {m}_{S_VIS_SIZE}_{S_VIS}_seed{seed}")
    elif name in ("text_eqtime", "text_eqtime_lr"):
        # GPT-2 gets the mean BDH training time (3 seeds); steps = that time / GPT-2's measured time per step.
        # The cosine schedule is set for the full step count, so the run is a complete, longer training.
        bt, gs = [], []
        for seed in S_SEEDS:
            b = os.path.join(RES, "lm", f"bdh_{S_LM_SIZE}_{S_TEXT}_seed{seed}.json")
            g = os.path.join(RES, "lm", f"gpt2_{S_LM_SIZE}_{S_TEXT}_seed{seed}.json")
            if not (os.path.exists(b) and os.path.exists(g)):
                sys.exit(f"text_eqtime needs the text_main results of BDH and GPT-2 (missing for seed {seed})")
            br, gr = json.load(open(b)), json.load(open(g))
            bt.append(br["train_time_s"])
            gs.append(gr["train_time_s"] / gr["steps_done"])
        steps = int(sum(bt) / len(bt) / (sum(gs) / len(gs)))
        print(f"BDH trains {sum(bt) / len(bt) / 60:.1f} min; GPT-2 {sum(gs) / len(gs):.4f} s/step -> {steps} steps")
        if name == "text_eqtime":
            for seed in S_SEEDS:
                L.append(f"{lm} --model gpt2 --steps {steps} --seed {seed} {hp('gpt2', S_LM_SIZE, S_TEXT)} "
                         f"{S_TEXT_PRECISION} --eval_every 2000 --save --tag gpt2_{S_LM_SIZE}_{S_TEXT}_eqtime_seed{seed}")
        else:  # is the short-sweep lr (8e-3) too high for a 6x longer run? same run, smaller lr, own result folder
            hp('gpt2', S_LM_SIZE, S_TEXT)  # exits if missing
            g = json.load(open(os.path.join(RES, "hp_best", f"gpt2_{S_LM_SIZE}_{S_TEXT}.json")))
            for lr in (2e-3, 4e-3):  # no --hp here: it would override --lr
                L.append(f"{lm} --model gpt2 --steps {steps} --seed 1 --lr {lr} --wd {g['wd']} --dropout {g['dropout']} "
                         f"{S_TEXT_PRECISION} --eval_every 2000 --out lm_eqtime_lr "
                         f"--tag gpt2_{S_LM_SIZE}_{S_TEXT}_eqtime_lr{lr:g}_seed1")
    elif name == "vis_eqtime":
        b = os.path.join(RES, "vision", f"bdh_{S_VIS_SIZE}_{S_VIS}_seed1.json")
        v = os.path.join(RES, "vision", f"vit_{S_VIS_SIZE}_{S_VIS}_seed1.json")
        if not (os.path.exists(b) and os.path.exists(v)):
            sys.exit("vis_eqtime needs the seed-1 results of vis_main")
        br, vr = json.load(open(b)), json.load(open(v))
        ep = int(br["train_time_s"] / (vr["train_time_s"] / vr["epochs_done"]))
        L.append(f"{vis} --model vit --epochs {ep} --seed 1 {hp('vit', S_VIS_SIZE, S_VIS)} --save "
                 f"--tag vit_{S_VIS_SIZE}_{S_VIS}_eqtime_seed1")
    with open(os.path.join(QDIR, f"{name}.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


# ---------------- ICL on Omniglot ----------------
ICL_MODELS = ["bdh", "gpt2", "proto"]
ICL_LRS = [5e-4, 1e-3, 2e-3, 4e-3]
ICL_HP_STEPS, ICL_STEPS, ICL_SEEDS = 5000, 30000, [1, 2, 3]
ICL = ("icl_smoke", "icl_probe", "icl_hp", "icl_main", "icl_hp_ext", "icl_main_fix")
# after icl_probe: both token layouts are studied (fused: memory capacity; pair: how ICL emerges);
# ProtoNet has no sequence model, so it has a single variant
ICL_VARIANTS = [("bdh", "pair"), ("bdh", "fused"), ("gpt2", "pair"), ("gpt2", "fused"), ("proto", "pair")]


def icl_key(m, layout):
    return "proto" if m == "proto" else f"{m}_{layout}"


def icl_phase(name):
    L, t = [], "python gpu/train_icl.py"
    if name == "icl_smoke":
        for m in ICL_MODELS:
            L.append(f"{t} --model {m} --steps 300 --eval_every 100 --val_episodes 200 --test_episodes 200 "
                     f"--full_eval --out smoke_icl --tag {m}")
    elif name == "icl_probe":
        for layout in ("pair", "fused"):
            for m in ("bdh", "gpt2"):
                L.append(f"{t} --model {m} --layout {layout} --steps 6000 --lr 1e-3 --eval_every 250 --val_episodes 300 "
                         f"--out probe_icl --tag {m}_{layout}")
    elif name == "icl_hp":
        for m, layout in ICL_VARIANTS:
            for lr in ICL_LRS:
                L.append(f"{t} --model {m} --layout {layout} --steps {ICL_HP_STEPS} --lr {lr} --wd 0.1 --out hp_icl "
                         f"--tag {icl_key(m, layout)}_lr{lr:g}")
    elif name == "icl_hp_ext":
        for lr in (2.5e-4, 1.25e-4):
            L.append(f"{t} --model bdh --layout pair --steps {ICL_HP_STEPS} --lr {lr} --wd 0.1 --out hp_icl "
                     f"--tag bdh_pair_lr{lr:g}")
    elif name == "icl_main_fix":
        best = json.load(open(os.path.join(RES, "hp_best", "icl_bdh_pair.json")))
        used = json.load(open(os.path.join(RES, "icl", "bdh_pair_seed1.json")))["args"]["lr"]
        if best["lr"] == used:
            print(f"BDH pair: best lr is still {used:g}; nothing to rerun")
        else:
            print(f"BDH pair: best lr {best['lr']:g} (main runs used {used:g}) -> 3 new runs in gpu/results/icl_fix")
            for seed in ICL_SEEDS:
                L.append(f"{t} --model bdh --layout pair --steps {ICL_STEPS} --seed {seed} "
                         f"--hp gpu/results/hp_best/icl_bdh_pair.json --full_eval --save --out icl_fix "
                         f"--tag bdh_pair_lr{best['lr']:g}_seed{seed}")
        with open(os.path.join(QDIR, f"{name}.txt"), "w") as fh:
            fh.write("".join(x + "\n" for x in L))
        return
    elif name == "icl_main":
        for seed in ICL_SEEDS:
            for m, layout in ICL_VARIANTS:
                k = icl_key(m, layout)
                f = os.path.join(RES, "hp_best", f"icl_{k}.json")
                if not os.path.exists(f):
                    sys.exit(f"missing {f}: run icl_hp and `python3 gpu/sweep.py pick icl` first")
                L.append(f"{t} --model {m} --layout {layout} --steps {ICL_STEPS} --seed {seed} "
                         f"--hp gpu/results/hp_best/icl_{k}.json --full_eval --save --tag {k}_seed{seed}")
    with open(os.path.join(QDIR, f"{name}.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


# ---------------- grokking, ICL on modular arithmetic, data distribution; long ICL run ----------------
MOD = ("grok_e1", "mod_e2", "mod_e3", "mod_e2s", "mod_e2m", "mod_he", "mod_bdh", "comp", "icl_long")


BDH_D, BDH_MULT = 256, 16  # BDH size for mod_bdh


def mod_best(m):
    """Best mod_e2s point of a model: highest final OOD accuracy, then train accuracy."""
    best = None
    for f in glob.glob(os.path.join(RES, "modular_he", f"scan_{m}_*.json")):
        r = json.load(open(f))
        key = (round(r["final"]["ood"]["late"], 2), r["final"]["train"]["late"])
        print(f"  {os.path.basename(f)}: OOD {key[0]:.2f} train {key[1]:.3f}")
        if best is None or key > best[0]:
            best = (key, r["args"]["lr"], r["args"]["wd"])
    if best is None:
        sys.exit("mod_e2s results missing")
    print(f"{m}: lr {best[1]:g} wd {best[2]:g}")
    return best[1], best[2]


def mod_phase(name):
    L = []
    if name == "grok_e1":  # classic grokking (Power et al. 2022): (x + y) mod 97
        for frac in (0.3, 0.5):
            for seed in (1, 2):
                for m in ("bdh", "gpt2"):
                    L.append(f"python gpu/grokking.py --model {m} --op add --frac {frac} --wd 1.0 --steps 50000 "
                             f"--seed {seed} --precision fp32 --tag {m}_add_frac{frac:g}_wd1_seed{seed}")
        for m in ("bdh", "gpt2"):  # control without weight decay
            L.append(f"python gpu/grokking.py --model {m} --op add --frac 0.3 --wd 0 --steps 50000 --seed 1 "
                     f"--precision fp32 --stop_after_grok 5000 --tag {m}_add_frac0.3_wd0_seed1")
    elif name == "mod_e2":  # grokking vs in-context learning (He et al. 2024): number of tasks x depth
        for n_task in (16, 64, 256):
            for depth in (2, 4):
                for m in ("bdh", "gpt2"):
                    L.append(f"python gpu/modular_icl.py --model {m} --n_task {n_task} --n_layer {depth} "
                             f"--steps 50000 --tag {m}_t{n_task}_L{depth}")
    elif name == "mod_e3":  # data distribution (Chan et al. 2022): task frequency x kind of context
        contexts = {"pure": "", "noisy": "--purity 0.7", "nonbursty": "--nonbursty 0.5"}
        for zipf in (0.0, 1.5):
            for cname, flags in contexts.items():
                for m in ("bdh", "gpt2"):
                    L.append(f"python gpu/modular_icl.py --model {m} --n_task 128 --n_layer 2 --zipf {zipf:g} "
                             f"{flags} --steps 50000 --out modular_dist --tag {m}_t128_zipf{zipf:g}_{cname}".replace("  ", " "))
    elif name == "mod_e2s":  # E2 again with the He et al. sampler (rectangular tasks, balanced aligned batches):
        # lr x wd scan, 512 tasks, depth 2, 20k steps of batch 512
        grid = {"gpt2": [(lr, wd) for lr in (1.5e-4, 3e-4, 6e-4, 1.2e-3) for wd in (0.5, 2.0)],
                "bdh": [(lr, wd) for lr in (3e-4, 1.2e-3) for wd in (0.5, 2.0)]}
        for m, pts in grid.items():
            for lr, wd in pts:
                L.append(f"python gpu/modular_icl.py --model {m} --n_task 512 --n_layer 2 --steps 20000 --batch 512 "
                         f"{'--accum 2 ' if m == 'bdh' else ''}--lr {lr:g} --wd {wd:g} --out modular_he "
                         f"--tag scan_{m}_lr{lr:g}_wd{wd:g}")
    elif name == "mod_e2m":  # main E2: number of tasks x depth with the best scan point of each model
        for m in ("bdh", "gpt2"):
            lr, wd = mod_best(m)
            for n_task in (32, 128, 512):
                for depth in (2, 4):
                    L.append(f"python gpu/modular_icl.py --model {m} --n_task {n_task} --n_layer {depth} --steps 50000 "
                             f"--batch 512 {'--accum 2 ' if m == 'bdh' else ''}--lr {lr:g} --wd {wd:g} "
                             f"--out modular_he --tag {m}_t{n_task}_L{depth}")
    elif name == "mod_he":  # replication of He et al. at their scale (GPT-2 width 512, batch 1024, 200k steps)
        for depth in (2, 4):
            L.append(f"python gpu/modular_icl.py --model gpt2 --d 512 --n_task 512 --n_layer {depth} --steps 200000 "
                     f"--batch 1024 --accum {depth // 2} --lr 1.5e-4 --wd 2 --precision amp --eval_every 1000 "
                     f"--out modular_he --tag he_gpt2_d512_L{depth}_t512")
    elif name == "mod_bdh":  # BDH at the scale where GPT-2 learned ICL (mod_he); two learning rates
        for lr in (1.5e-4, 5e-4):
            L.append(f"python gpu/modular_icl.py --model bdh --d {BDH_D} --mult {BDH_MULT} --n_task 512 --n_layer 4 "
                     f"--steps 200000 --batch 1024 --accum 4 --lr {lr:g} --wd 2 --precision amp --eval_every 1000 "
                     f"--out modular_he --tag he_bdh_d{BDH_D}_m{BDH_MULT}_L4_t512_lr{lr:g}")
    elif name == "comp":  # weights vs context: named + / x and rules alpha*(x+y) + beta*x*y inferred from examples
        for v in ("A", "B"):
            L.append(f"python gpu/compose_icl.py --model gpt2 --variant {v} --d 512 --n_layer 4 --accum 2 "
                     f"--lr 1.5e-4 --tag gpt2_d512_L4_{v}")
        for lr in (1.5e-4, 5e-4):
            for v in ("A", "B"):
                L.append(f"python gpu/compose_icl.py --model bdh --variant {v} --d {BDH_D} --mult {BDH_MULT} --n_layer 4 "
                         f"--accum 4 --ckpt_layers --lr {lr:g} --tag bdh_d{BDH_D}_m{BDH_MULT}_L4_{v}_lr{lr:g}")
    elif name == "icl_long":  # Omniglot, BDH pair: does a smaller lr catch up with a longer training?
        for lr in (5e-4, 2.5e-4, 1.25e-4):
            L.append(f"python gpu/train_icl.py --model bdh --layout pair --steps 60000 --lr {lr} --wd 0.1 "
                     f"--full_eval --out icl_long --tag bdh_pair_lr{lr:g}_60k")
    with open(os.path.join(QDIR, f"{name}.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def estimate_icl():
    r = {m: json.load(open(f)) for m in ICL_MODELS
         for f in [os.path.join(RES, "smoke_icl", f"{m}.json")] if os.path.exists(f)}
    if len(r) < len(ICL_MODELS):
        sys.exit("icl_smoke results missing")
    print("icl_smoke:")
    for m, v in r.items():
        print(f"  {m:6s} {v['train_time_s'] / v['steps_done']:.3f} s/step, wall {v['wall_s'] / 60:.1f} min "
              f"(incl. evaluation), mem {v.get('peak_mem_gb', 0):.1f} GB")
    sps = {m: v["train_time_s"] / v["steps_done"] for m, v in r.items()}
    # evaluation: smoke uses 200 test episodes; the main runs use 5000 -> scale the measured evaluation time
    ev = {m: max(0.0, v["wall_s"] - v["train_time_s"]) for m, v in r.items()}
    hp = sum(sps[m] * ICL_HP_STEPS * len(ICL_LRS) for m in ICL_MODELS)
    main = sum((sps[m] * ICL_STEPS + ev[m] * 25 * 0.6) * len(ICL_SEEDS) for m in ICL_MODELS)
    for k, s in (("icl_hp", hp), ("icl_main", main)):
        print(f"  {k:9s} {s / 3600:6.1f} GPU-h  ->  ~{s / 3600 / 2:5.1f} h on 2 GPUs")


def estimate_small():
    """Hours of the small study from the smoke runs (GPU time; wall time = sum / 2 GPUs, plus queueing)."""
    r = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RES, "smoke", "*.json"))}
    need = [f"text_{m}" for m in LM_MODELS] + ["vis_bdh", "vis_vit"]
    miss = [k for k in need if k not in r]
    if miss:
        sys.exit(f"smoke results missing: {miss}")
    print("smoke runs:")
    for k, v in sorted(r.items()):
        extra = f"skipped steps {v.get('skipped_steps')}, " if "skipped_steps" in v else ""
        if k.startswith("text"):
            print(f"  {k:20s} {v['train_time_s'] / v['steps_done']:.3f} s/step, val {v.get('final_val', float('nan')):.3f}, "
                  f"{extra}mem {v.get('peak_mem_gb', 0):.1f} GB, {v.get('amp_dtype')}")
        else:
            print(f"  {k:20s} {v['train_time_s'] / v['epochs_done'] / 60:.2f} min/epoch, acc "
                  f"{v.get('final_test_acc', float('nan')):.3f}, {extra}mem {v.get('peak_mem_gb', 0):.1f} GB")
    # text phases run in fp32: use the fp32 smoke speed where it was measured (BDH variants)
    tk = {m: f"text_{m}_fp32" if f"text_{m}_fp32" in r else f"text_{m}" for m in LM_MODELS}
    sps = {m: r[tk[m]]["train_time_s"] / r[tk[m]]["steps_done"] for m in LM_MODELS}
    spe = {m: r[f"vis_{m}"]["train_time_s"] / r[f"vis_{m}"]["epochs_done"] for m in ("bdh", "vit")}
    ph = {"text_hp": sum(sps[m] * S_TEXT_HP_STEPS * 8 for m in LM_MODELS),
          "text_main": sum(sps[m] * S_TEXT_STEPS * len(S_SEEDS) for m in LM_MODELS),
          # hp runs train on 45k of the 50k images
          "vis_hp": sum(spe[m] * 0.9 * S_VIS_HP_EPOCHS * 8 for m in ("bdh", "vit")),
          "vis_main": sum(spe[m] * S_VIS_EPOCHS * len(S_SEEDS) for m in ("bdh", "vit")),
          "vis_eqtime": spe["bdh"] * S_VIS_EPOCHS}
    print("\nestimated (training only; evaluation adds ~10-20%):")
    for k, s in ph.items():
        print(f"  {k:11s} {s / 3600:6.1f} GPU-h  ->  ~{s / 3600 / 2:5.1f} h on 2 GPUs")
    tot = sum(ph.values()) / 3600
    print(f"  {'total':11s} {tot:6.1f} GPU-h  ->  ~{tot / 2:5.1f} h on 2 GPUs")


def estimate():
    """GPU hours per phase, from smoke-run speed (1 GPU; divide by the number of GPUs)."""
    sm = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RES, "smoke", "*.json"))}
    if not sm:
        sys.exit("run the smoke phase first")
    sps = {k: r["train_time_s"] / max(1, r.get("steps_done", 1)) for k, r in sm.items() if k.startswith("lm_")}
    spe = {k: r["train_time_s"] / max(1, r.get("epochs_done", 1)) for k, r in sm.items() if k.startswith("vis_")}
    for k, r in sorted(sm.items()):
        print(f"{k:18s} peak mem {r.get('peak_mem_gb', float('nan')):5.1f} GB  "
              + (f"{sps[k]:.2f} s/step" if k in sps else f"{spe.get(k, 0) / 60:.1f} min/epoch"))
    h = lambda s: s / 3600  # noqa: E731
    lm_hp = sum(sps[f"lm_{m}_s"] * LM_HP_STEPS * 30 for m in LM_MODELS)
    lm_main = sum(sps[f"lm_{m}_{s}"] * LM_STEPS[s] * len(LM_SEEDS[s]) * len(LM_DATA) for m in LM_MODELS for s in ("s", "m"))
    vis_hp = sum(spe[f"vis_{m}_s"] * VIS_HP_EPOCHS * 24 for m in ("bdh", "vit"))
    vis_main = sum(spe[f"vis_{m}_s"] * ep * 3 for m in ("bdh", "vit") for ep in VIS_DATA.values()) * 0.6 + \
        sum(spe[f"vis_{m}_m"] * 200 * 2 for m in ("bdh", "vit")) + spe["vis_bdh_causal_s"] * 200
    print(f"\nlm_hp ~{h(lm_hp):.0f} h, lm_main ~{h(lm_main):.0f} h, vis_hp ~{h(vis_hp):.0f} h, vis_main ~{h(vis_main):.0f} h"
          " (GPU hours; MNIST/Fashion/SVHN differ in size from CIFAR, so vis_main is rough)")


if __name__ == "__main__":
    os.makedirs(QDIR, exist_ok=True)
    if sys.argv[1] == "estimate":
        estimate()
    elif sys.argv[1] == "estimate_small":
        estimate_small()
    elif sys.argv[1] == "estimate_icl":
        estimate_icl()
    else:
        mod_phase(sys.argv[1]) if sys.argv[1] in MOD else icl_phase(sys.argv[1]) if sys.argv[1] in ICL \
            else small_phase(sys.argv[1]) if sys.argv[1] in SMALL else phase(sys.argv[1])
        print(open(os.path.join(QDIR, f"{sys.argv[1]}.txt")).read().count("\n"), "jobs ->",
              f"gpu/queues/{sys.argv[1]}.txt")
