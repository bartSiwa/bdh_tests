"""CSV tables of the GPU study for the report page (means over seeds). Output: gpu/results/report/*.csv"""
import csv
import glob
import json
import math
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "report")
os.makedirs(OUT, exist_ok=True)
LN2 = math.log(2)


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(name, len(rows))


def label_lm(tag, model):
    if "_eqtime_" in tag:
        return "GPT-2 (czas BDH)"
    return {"bdh": "BDH", "bdh_eq8": "BDH Eq. (8)", "gpt2": "GPT-2"}[model]


runs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(RES, "lm", "*.json"))):
    r = json.load(open(f))
    runs[label_lm(os.path.basename(f), r["args"]["model"])].append(r)
# GPT-2 at equal time with smaller learning rates (one seed each)
for f in sorted(glob.glob(os.path.join(RES, "lm_eqtime_lr", "*.json"))):
    r = json.load(open(f))
    runs["GPT-2 (czas BDH; lr %d·10⁻³)" % round(r["args"]["lr"] * 1000)].append(r)
ORDER = ["BDH", "GPT-2", "GPT-2 (czas BDH)"] + sorted(k for k in runs if "; lr" in k) + ["BDH Eq. (8)"]
final, curves = [], []
for lab in ORDER:
    rs = runs[lab]
    tb = [r["final_test"] / LN2 for r in rs]
    final.append([lab, round(rs[0]["params"] / 1e6, 2), len(rs), rs[0]["steps_done"],
                  round(st.mean(r["train_time_s"] for r in rs) / 60, 1), round(st.mean(tb), 4),
                  round(st.stdev(tb), 4) if len(tb) > 1 else "", round(st.mean(r["tokens_per_s"] for r in rs) / 1e3, 1),
                  rs[0]["args"]["lr"]])
    by = defaultdict(list)
    for r in rs:
        for c in r["curve"]:
            by[c["step"]].append(c)
    for s in sorted(by):
        if s == 0 or len(by[s]) < len(rs):
            continue
        cs = by[s]
        curves.append([lab, s, round(s * 32 * 256 / 1e6, 2), round(st.mean(c["train_time_s"] for c in cs) / 60, 2),
                       round(st.mean(c["val"] for c in cs) / LN2, 4)])
write("gpu_text_final.csv", ["model", "params_m", "seeds", "steps", "train_min", "test_bpb", "test_bpb_std",
                             "ktok_per_s", "lr"], final)
write("gpu_text_curves.csv", ["model", "step", "mtokens", "train_min", "val_bpb"], curves)

rows, lc = [], []
for lab, m in (("BDH", "bdh"), ("BDH Eq. (8)", "bdh_eq8")):
    r = json.load(open(os.path.join(RES, "lm", f"{m}_xs_tinystories_seed1.json")))
    for i, s in enumerate(r["sparsity"], 1):
        rows.append([lab, i, round(100 * s["x_active"], 1), round(100 * s["xy_active"], 2), round(s["x_norm"], 1)])
    for k, v in r["long_context"].items():
        lc.append([lab, k, round(v / LN2, 3)])
write("gpu_text_layers.csv", ["model", "layer", "x_active_pct", "xy_active_pct", "x_norm"], rows)
write("gpu_text_longctx.csv", ["model", "positions", "loss_bpb"], lc)

vr = defaultdict(list)
for f in sorted(glob.glob(os.path.join(RES, "vision", "*.json"))):
    r = json.load(open(f))
    lab = "ViT (czas BDH)" if "_eqtime_" in f else {"bdh": "BDH-Vision", "vit": "ViT"}[r["args"]["model"]]
    vr[lab].append(r)
final, curves = [], []
for lab in ("BDH-Vision", "ViT", "ViT (czas BDH)"):
    rs = vr[lab]
    acc = [100 * r["final_test_acc"] for r in rs]
    final.append([lab, round(rs[0]["params"] / 1e6, 2), len(rs), rs[0]["epochs_done"],
                  round(st.mean(r["train_time_s"] for r in rs) / 60, 1), round(st.mean(acc), 2),
                  round(st.stdev(acc), 2) if len(acc) > 1 else "", round(st.mean(r["infer_img_per_s"] for r in rs))])
    by = defaultdict(list)
    for r in rs:
        for c in r["curve"]:
            by[c["epoch"]].append(c)
    for e in sorted(by):
        cs = by[e]
        if len(cs) < len(rs) or (lab == "ViT (czas BDH)" and e % 5):
            continue
        curves.append([lab, e, round(st.mean(c["train_time_s"] for c in cs) / 60, 2),
                       round(100 * st.mean(c["eval_acc"] for c in cs), 2)])
write("gpu_vision_final.csv", ["model", "params_m", "seeds", "epochs", "train_min", "test_acc", "test_acc_std",
                               "img_per_s"], final)
write("gpu_vision_curves.csv", ["model", "epoch", "train_min", "test_acc"], curves)
