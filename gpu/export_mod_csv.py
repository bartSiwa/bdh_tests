"""CSV tables of the grokking (E1) and modular in-context learning (mod_he) studies for the report page.
Output: gpu/results/report/grok_*.csv and modhe_*.csv"""
import csv
import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "report")
os.makedirs(OUT, exist_ok=True)
NAME = {"bdh": "BDH", "gpt2": "GPT-2"}


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(name, len(rows))


def r(v, n=2):
    return None if v is None else round(v, n)


# ---------------- E1: grokking, (x + y) mod 97 ----------------
curves, summary = [], []
runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "grok", "*.json")))}
for tag, d in runs.items():
    a = d["args"]
    if a["seed"] != 1:
        continue
    label = f"{NAME[a['model']]}" + (" bez weight decay" if a["wd"] == 0 else "")
    for c in d["curve"]:
        if c["step"] > 10000:
            break
        xy = c.get("xy_active")
        curves.append([label, a["frac"], c["step"], r(100 * c["train_acc"], 1), r(100 * c["val_acc"], 1),
                       r(c["param_norm"], 1), r(100 * st.mean(xy), 2) if xy else None])
write("grok_curves.csv", ["model", "frac", "step", "train_acc", "val_acc", "param_norm", "xy_active"], curves)

for m in ("bdh", "gpt2"):
    for frac in (0.3, 0.5):
        ds = [d for d in runs.values() if d["args"]["model"] == m and d["args"]["frac"] == frac and d["args"]["wd"] > 0]
        tr = [d["step_train99"] for d in ds if d["step_train99"] is not None]
        va = [d["step_val99"] for d in ds if d["step_val99"] is not None]
        summary.append([NAME[m], int(100 * frac), len(ds), round(st.mean(tr)) if tr else None,
                        round(st.mean(va)) if va else None,
                        round(st.mean(va) - st.mean(tr)) if tr and va else None])
    d0 = [d for d in runs.values() if d["args"]["model"] == m and d["args"]["wd"] == 0]
    for d in d0:
        summary.append([NAME[m] + " bez weight decay", int(100 * d["args"]["frac"]), 1,
                        d["step_train99"], d["step_val99"], None])
write("grok_summary.csv", ["model", "frac_pct", "seeds", "step_train99", "step_val99", "gap"], summary)

# ---------------- mod_he: GPT-2 at the scale of He et al. (512 tasks, width 512) ----------------
curves, bypos, final = [], [], []
for f in sorted(glob.glob(os.path.join(RES, "modular_he", "he_*.json"))):
    d = json.load(open(f))
    a = d["args"]
    label = f"{NAME[a['model']]}, {a['n_layer']} warstwy"
    for c in d["curve"]:
        curves.append([label, c["step"], r(100 * c["train"], 1), r(100 * c["id"], 1), r(100 * c["ood"], 1),
                       r(c["train_loss"], 3)])
    for i, v in enumerate(d["final"]["ood"]["by_pos"]):
        bypos.append([label, i, r(100 * v, 1)])
    F = d["final"]
    final.append([label, a["n_layer"], d["params"], r(100 * F["train"]["late"], 1), r(100 * F["id"]["late"], 1),
                  r(100 * F["ood"]["late"], 1), r(100 * F["iwl_train_pairs"], 1), r(100 * F["ood_ablation"], 1),
                  d["milestones"]["ood_50"], r(d["train_time_s"] / 3600, 1)])
write("modhe_curves.csv", ["model", "step", "train", "id", "ood", "loss"], curves)
write("modhe_bypos.csv", ["model", "earlier_examples", "ood"], bypos)
write("modhe_final.csv", ["model", "layers", "params", "train", "id", "ood", "iwl", "ood_ablation", "step_ood50",
                          "train_h"], final)
