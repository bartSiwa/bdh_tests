"""Writes the job queues of the GPU study (one command per line) to gpu/queues/<phase>.txt.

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


def hp(kind_model, size, data):
    f = os.path.join(RES, "hp_best", f"{kind_model}_{size}_{data}.json")
    if not os.path.exists(f):
        sys.exit(f"missing {f}: run the sweep phase and `python gpu/sweep.py pick ...` first")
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
        os.system(f"cd {os.path.dirname(HERE)} && python gpu/sweep.py emit lm --models {' '.join(LM_MODELS)} "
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
        os.system(f"cd {os.path.dirname(HERE)} && python gpu/sweep.py emit vision --models bdh vit --vsize s "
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
    else:
        phase(sys.argv[1])
        print(open(os.path.join(QDIR, f"{sys.argv[1]}.txt")).read().count("\n"), "jobs ->",
              f"gpu/queues/{sys.argv[1]}.txt")
