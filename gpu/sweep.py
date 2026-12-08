"""Hyperparameter search, the same protocol for every model (so Eq. (8) gets its own tuned settings).

1) emit the commands of a grid (one line per run), e.g.
     python gpu/sweep.py emit lm --models bdh bdh_eq8 gpt2 --size s --data enwik8 --steps 3000 > q_hp.txt
     python gpu/sweep.py emit vision --models bdh vit --data cifar10 --epochs 30 > q_vhp.txt
2) run them:   bash gpu/run_queue.sh q_hp.txt          (spreads lines over all visible GPUs)
3) pick:       python gpu/sweep.py pick lm --size s --data enwik8
   -> gpu/results/hp_best/<model>_<size>_<data>.json (+ a table of all runs on stdout and in sweep_*.csv)

Search: grid over learning rate x weight decay x dropout on a short budget (default 15% of the final run);
the best setting by validation loss (LM) / validation accuracy (vision, held-out 5k of train) is then used for
the long runs with several seeds. A setting is "diverged" if the loss went NaN or blew up.
"""
import argparse
import csv
import glob
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")  # standard library only: runs on the gateway's plain python3

GRIDS = {
    "full": {
        "lm": {"lr": [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3], "wd": [0.0, 0.1, 0.3], "dropout": [0.0, 0.1]},
        "vision": {"lr": [5e-4, 1e-3, 2e-3, 4e-3], "wd": [0.05, 0.1, 0.3], "dropout": [0.0, 0.1]},
    },
    # the small study (student partition): 4 learning rates x 2 weight decays, dropout fixed at 0.1
    "small": {
        "lm": {"lr": [5e-4, 1e-3, 2e-3, 4e-3], "wd": [0.0, 0.1], "dropout": [0.1]},
        "vision": {"lr": [5e-4, 1e-3, 2e-3, 4e-3], "wd": [0.05, 0.2], "dropout": [0.1]},
    },
    # extension after the first text sweep: BDH Eq.(8) and GPT-2 were best at lr = 4e-3, the top of "small"
    "small_ext": {
        "lm": {"lr": [8e-3, 1.6e-2], "wd": [0.0, 0.1], "dropout": [0.1]},
        "vision": {"lr": [8e-3], "wd": [0.05, 0.2], "dropout": [0.1]},
    },
}
GRID = GRIDS["full"]


def fmt(v):
    return f"{v:g}"


def emit(a):
    g = GRIDS[a.grid][a.kind]
    for m, lr, wd, dr in itertools.product(a.models, g["lr"], g["wd"], g["dropout"]):
        if a.kind == "lm":
            tag = f"{m}_{a.size}_{a.data}_lr{fmt(lr)}_wd{fmt(wd)}_do{fmt(dr)}"
            print(f"python gpu/train_lm.py --model {m} --size {a.size} --data {a.data} --steps {a.steps} "
                  f"--block {a.block} --batch {a.batch} --lr {lr} --wd {wd} --dropout {dr} --long_ctx 0 "
                  f"--eval_every {max(100, a.steps // 10)} --final_eval_batches 50 --out hp_lm --tag {tag} {a.extra}"
                  .strip())
        else:
            tag = f"{m}_{a.vsize}_{a.data}_lr{fmt(lr)}_wd{fmt(wd)}_do{fmt(dr)}"
            print(f"python gpu/train_vision.py --model {m} --size {a.vsize} --data {a.data} --epochs {a.epochs} "
                  f"--lr {lr} --wd {wd} --dropout {dr} --holdout 5000 --out hp_vision --tag {tag} {a.extra}".strip())


def pick(a):
    rows = []
    if a.kind == "lm":
        files = glob.glob(os.path.join(RESULTS, "hp_lm", f"*_{a.size}_{a.data}_lr*.json"))
    elif a.kind == "icl":
        files = glob.glob(os.path.join(RESULTS, "hp_icl", "*_lr*.json"))
    else:
        files = glob.glob(os.path.join(RESULTS, "hp_vision", f"*_{a.vsize}_{a.data}_lr*.json"))
    for f in files:
        r = json.load(open(f))
        ar = r["args"]
        if a.kind == "lm":
            score = r.get("final_val", float("inf"))  # lower is better
        else:
            score = -r.get("final_val_acc", -1.0)  # higher accuracy is better
        key = ar["model"]
        if a.kind == "icl" and key != "proto":
            key = f"{key}_{ar.get('layout', 'pair')}"  # one best setting per model and token layout
        rows.append({"model": key, "lr": ar["lr"], "wd": ar["wd"], "dropout": ar["dropout"],
                     "score": score, "diverged": r.get("diverged", False), "train_min": r["train_time_s"] / 60})
    if not rows:
        sys.exit("no sweep results found")
    rows.sort(key=lambda r: (r["model"], r["score"]))
    name = "sweep_icl_omniglot.csv" if a.kind == "icl" else f"sweep_{a.kind}_{a.size if a.kind == 'lm' else a.vsize}_{a.data}.csv"
    with open(os.path.join(RESULTS, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.makedirs(os.path.join(RESULTS, "hp_best"), exist_ok=True)
    for m in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == m and not r["diverged"]]
        print(f"\n{m}: {len(rs)} finished runs (score = {'val loss' if a.kind == 'lm' else '-val acc'})")
        for r in rs[:5]:
            print(f"  lr={r['lr']:g} wd={r['wd']:g} dropout={r['dropout']:g}  score={r['score']:.4f}")
        if rs:
            b = rs[0]
            best = {"lr": b["lr"], "wd": b["wd"], "dropout": b["dropout"], "sweep_score": b["score"]}
            # the best lr at the edge of the grid means the grid was too narrow: say so
            # the edge of the lr values actually tried for this model (all grids together)
            tried = sorted({r["lr"] for r in rows if r["model"] == m})
            g = [tried[0], tried[-1]]
            if b["lr"] in (g[0], g[-1]):
                best["warning"] = "best lr is at the edge of the grid; extend GRID and rerun"
                print("  !! best lr at the edge of the grid")
            size = a.size if a.kind == "lm" else a.vsize
            fn = f"icl_{m}.json" if a.kind == "icl" else f"{m}_{size}_{a.data}.json"
            json.dump(best, open(os.path.join(RESULTS, "hp_best", fn), "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["emit", "pick"])
    p.add_argument("kind", choices=["lm", "vision", "icl"])
    p.add_argument("--models", nargs="+", default=["bdh", "bdh_eq8", "gpt2"])
    p.add_argument("--size", default="s")
    p.add_argument("--vsize", default="s")
    p.add_argument("--data", default="enwik8")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--extra", default="", help="extra flags appended to every command")
    p.add_argument("--grid", default="full", choices=list(GRIDS))
    a = p.parse_args()
    emit(a) if a.action == "emit" else pick(a)
