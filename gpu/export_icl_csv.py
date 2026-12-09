"""CSV tables of the Omniglot ICL study for the report page (means over seeds). Output: gpu/results/report/icl_*.csv
If gpu/results/icl_fix holds BDH pair runs with a retuned learning rate, they replace the BDH pair runs of icl_main."""
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "report")
os.makedirs(OUT, exist_ok=True)
LABEL = {"proto": "ProtoNet", "bdh_fused": "BDH (1 token)", "gpt2_fused": "GPT-2 (1 token)",
         "bdh_pair": "BDH (osobne tokeny)", "gpt2_pair": "GPT-2 (osobne tokeny)"}


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(name, len(rows))


runs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(RES, "icl", "*.json"))):
    runs[os.path.basename(f).rsplit("_seed", 1)[0]].append(json.load(open(f)))
fix = sorted(glob.glob(os.path.join(RES, "icl_fix", "bdh_pair_*.json")))
if fix:
    runs["bdh_pair"] = [json.load(open(f)) for f in fix]
    print("BDH pair: using", len(fix), "retuned runs from icl_fix")

grid, curves, prior, meta = [], [], [], []
for k, lab in LABEL.items():
    rs = runs[k]
    for c in rs[0]["test"]:
        n, s = c[:-1].split("w")
        acc = [100 * r["test"][c]["acc"] for r in rs]
        inside = int(n) <= 10 and int(s) <= 5
        grid.append([lab, f"{n}×{s}", int(n), int(s), int(inside), round(st.mean(acc), 2), round(st.stdev(acc), 2)])
    by = defaultdict(list)
    for r in rs:
        for x in r["curve"]:
            by[x["step"]].append(x["val_acc"])
    for step in sorted(by):
        if step <= 12000 and step % 500 == 0:
            curves.append([lab, step, round(100 * st.mean(by[step]), 2)])
    if k.endswith("_pair"):
        for c in ("5w10s", "20w10s"):
            bp = [r["test"][c].get("by_prior") for r in rs]
            if bp[0]:
                for p in sorted(bp[0], key=int):
                    prior.append([lab, c.replace("w", "×").rstrip("s"), int(p), round(100 * st.mean(b[p] for b in bp), 2)])
    ab = rs[0].get("ablation") or {}
    meta.append([lab, len(rs), rs[0]["args"]["lr"], round(st.mean(r["train_time_s"] for r in rs) / 60, 1),
                 round(st.mean(r.get("peak_mem_gb", 0) for r in rs), 1),
                 round(100 * st.mean(r["ablation"]["5w1s"] for r in rs), 1) if ab else ""])
write("icl_grid.csv", ["model", "condition", "n_way", "k_shot", "in_training_range", "acc", "acc_std"], grid)
write("icl_curves.csv", ["model", "step", "val_acc"], curves)
write("icl_prior.csv", ["model", "condition", "earlier_examples", "acc"], prior)
write("icl_meta.csv", ["model", "seeds", "lr", "train_min", "peak_mem_gb", "ablation_acc_5w1s"], meta)
