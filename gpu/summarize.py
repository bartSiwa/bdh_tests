"""Collects every result JSON into flat CSV tables in gpu/results/summary/ (mean and std over seeds).

  lm.csv        model, size, data, seeds, val/test bits per byte, speed, memory, train hours
  lm_curves.csv validation loss over steps and train time, every run
  lm_layers.csv BDH per-layer sparsity and x norm (seed 1)
  lm_longctx.csv BDH loss by position beyond the training length
  grok.csv      steps to 99% train / val accuracy, how many seeds grokked
  grok_curves.csv
  vision.csv    model, size, data, seeds, test accuracy, images/s, train minutes
  vision_curves.csv
  sweeps are summarised by `sweep.py pick`.
"""
import csv
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "summary")


def runs(sub):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, sub, "*.json"))):
        r = json.load(open(f))
        r["tag"] = os.path.basename(f)[:-5]
        out.append(r)
    return out


def write(name, rows):
    if not rows:
        return
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return round(st.mean(xs), 4), round(st.stdev(xs), 4) if len(xs) > 1 else None


def variant(tag):
    return "eqtime" if "_eqtime_" in tag else "main"


# ---------- language models ----------
g, curves, layers, longc = defaultdict(list), [], [], []
for r in runs("lm"):
    a = r["args"]
    key = (a["model"], a["size"], a["data"], variant(r["tag"]))
    g[key].append(r)
    for c in r["curve"]:
        curves.append({"tag": r["tag"], "model": a["model"], "size": a["size"], "data": a["data"], "seed": a["seed"],
                       "variant": variant(r["tag"]), "step": c["step"], "train_hours": round(c["train_time_s"] / 3600, 4),
                       "val_loss": round(c["val"], 4)})
    if a["seed"] == 1 and r.get("sparsity"):
        for i, s in enumerate(r["sparsity"], 1):
            layers.append({"model": a["model"], "size": a["size"], "data": a["data"], "layer": i,
                           **{k: round(v, 4) for k, v in s.items()}})
    if a["seed"] == 1 and r.get("long_context"):
        for k, v in r["long_context"].items():
            longc.append({"model": a["model"], "size": a["size"], "data": a["data"], "positions": k, "loss": round(v, 4)})
rows = []
for (m, s, d, v), rs in sorted(g.items()):
    ok = [r for r in rs if not r.get("diverged")]
    vb, vs = ms([r.get("final_val_bpb") for r in ok])
    tb, ts = ms([r.get("final_test_bpb") for r in ok])
    rows.append({"model": m, "size": s, "data": d, "variant": v, "params_m": round(rs[0]["params"] / 1e6, 2),
                 "seeds": len(ok), "diverged": len(rs) - len(ok), "val_bpb": vb, "val_bpb_std": vs,
                 "test_bpb": tb, "test_bpb_std": ts, "steps": rs[0].get("steps_done"),
                 "train_hours": ms([r["train_time_s"] / 3600 for r in rs])[0],
                 "ktok_per_s": ms([r["tokens_per_s"] / 1e3 for r in rs])[0],
                 "peak_mem_gb": ms([r.get("peak_mem_gb") for r in rs])[0],
                 "lr": rs[0]["args"]["lr"], "wd": rs[0]["args"]["wd"], "dropout": rs[0]["args"]["dropout"]})
write("lm.csv", rows)
write("lm_curves.csv", curves)
write("lm_layers.csv", layers)
write("lm_longctx.csv", longc)

# ---------- grokking ----------
g, curves = defaultdict(list), []
for r in runs("grok"):
    a = r["args"]
    g[(a["model"], a["op"], a["frac"], a["wd"])].append(r)
    for c in r["curve"][::5]:
        curves.append({"tag": r["tag"], "model": a["model"], "op": a["op"], "frac": a["frac"], "wd": a["wd"],
                       "seed": a["seed"], "step": c["step"], "train_acc": round(c["train_acc"], 4),
                       "val_acc": round(c["val_acc"], 4), "param_norm": round(c["param_norm"], 2)})
rows = []
for (m, op, fr, wd), rs in sorted(g.items()):
    t99, _ = ms([r["step_train99"] for r in rs])
    v99, v99s = ms([r["step_val99"] for r in rs])
    rows.append({"model": m, "op": op, "frac": fr, "wd": wd, "seeds": len(rs),
                 "grokked": sum(r["step_val99"] is not None for r in rs), "step_train99": t99,
                 "step_val99": v99, "step_val99_std": v99s, "max_steps": rs[0]["args"]["steps"],
                 "final_val_acc": ms([r["curve"][-1]["val_acc"] for r in rs])[0]})
write("grok.csv", rows)
write("grok_curves.csv", curves)

# ---------- vision ----------
g, curves = defaultdict(list), []
for r in runs("vision"):
    a = r["args"]
    g[(a["model"], a["size"], a["data"], variant(r["tag"]))].append(r)
    for c in r["curve"]:
        curves.append({"tag": r["tag"], "model": a["model"], "size": a["size"], "data": a["data"], "seed": a["seed"],
                       "variant": variant(r["tag"]), "epoch": c["epoch"],
                       "train_min": round(c["train_time_s"] / 60, 2), "test_acc": round(100 * c["eval_acc"], 2)})
rows = []
for (m, s, d, v), rs in sorted(g.items()):
    acc, acc_s = ms([100 * r["final_test_acc"] for r in rs if "final_test_acc" in r])
    rows.append({"model": m, "size": s, "data": d, "variant": v, "params_m": round(rs[0]["params"] / 1e6, 2),
                 "seeds": len(rs), "epochs": rs[0]["epochs_done"], "test_acc": acc, "test_acc_std": acc_s,
                 "train_min": ms([r["train_time_s"] / 60 for r in rs])[0],
                 "img_per_s": ms([r["infer_img_per_s"] for r in rs])[0],
                 "peak_mem_gb": ms([r.get("peak_mem_gb") for r in rs])[0],
                 "xy_active_mean": ms([st.mean(x["xy_active"] for x in r["sparsity"]) for r in rs
                                       if r.get("sparsity")])[0]})
write("vision.csv", rows)
write("vision_curves.csv", curves)
