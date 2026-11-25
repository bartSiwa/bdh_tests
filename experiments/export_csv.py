"""Export all experiment results (JSON) to flat CSV files for the report page."""
import csv
import json
import math
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "csv")
os.makedirs(OUT, exist_ok=True)

LANG = {"lstm_800": "LSTM", "gpt2_800": "GPT-2", "bdh_800": "BDH",
        "gpt2_equal_time": "GPT-2 (czas BDH)"}
VIS = {"vit": "ViT", "bdh": "BDH-Vision", "bdh_causal": "BDH-Vision przyczynowy"}


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(name, len(rows))


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


curves, final = [], []
for tag, label in LANG.items():
    r = load(os.path.join(RES, f"{tag}.json"))
    if not r:
        continue
    for c in r["curve"]:
        curves.append([label, c["step"], c["tokens"], round(c["train_time_s"] / 60, 2), round(c["val"], 4)])
    final.append([label, r["params"], r["steps"], r["steps"] * r["batch"] * r["block"],
                  round(r["train_time_s"] / 60, 1), round(r["final_val"], 4),
                  round(r["final_val_bpb"], 3), round(r["s_per_step"], 2)])
write("lang_curves.csv", ["model", "step", "tokens", "train_min", "val_loss"], curves)
write("lang_final.csv", ["model", "params", "steps", "tokens", "train_min", "val_loss", "bits_per_byte",
                         "s_per_step"], final)

a = load(os.path.join(RES, "analysis.json"))
names = {"bdh": "BDH", "lstm": "LSTM"}
rows = []
for m, b in a["loss_by_position_trained_on_256"].items():
    for bucket, v in b.items():
        rows.append([names[m], bucket, round(v, 4)])
write("long_context.csv", ["model", "positions", "loss"], rows)

mem = a["inference_state_floats"]
macs = a["macs_per_token"]
rows = []
for T in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
    rows.append([T, round(mem["bdh_fixed"] * 2 / 2**20, 3), round(mem["gpt2_kv_per_token"] * T * 2 / 2**20, 3),
                 round(macs["bdh"] / 1e6, 2), round((macs["gpt2_at_T"]["256"] - 2 * 8 * 128 * 256
                                                     + 2 * 8 * 128 * T) / 1e6, 2)])
write("inference_cost.csv", ["context_tokens", "bdh_state_mb", "gpt2_kv_mb", "bdh_mmacs_per_token",
                             "gpt2_mmacs_per_token"], rows)

lat = a["latency_ms_per_token_1thread"]
eq = a["recurrent_equivalence"]
write("bdh_checks.csv", ["check", "value"], [
    ["recurrent_max_abs_logit_diff", eq["max_abs_logit_diff"]],
    ["recurrent_argmax_agreement", eq["argmax_agreement"]],
    ["bdh_ms_per_token", round(lat["bdh_recurrent"], 2)],
    ["gpt2_kv_ms_per_token", round(lat["gpt2_kv_cache_T256"], 2)],
    ["bdh_neurons_text", a["bdh_neurons"]],
    ["breakeven_tokens_memory", mem["breakeven_tokens"]],
])

sp = [["tekst", s["layer"], round(s["x_active"] * 100, 1), round(s["y_active"] * 100, 1),
       round(s["xy_active"] * 100, 1)] for s in a["bdh_sparsity"]]
vcurves, vfinal = [], []
for tag, label in VIS.items():
    r = load(os.path.join(RES, "vision", f"{tag}.json"))
    if not r:
        continue
    for c in r["curve"]:
        vcurves.append([label, c["epoch"], round(c["train_time_s"] / 60, 2), round(c["test_acc"] * 100, 2),
                        round(c["train_loss"], 4)])
    vfinal.append([label, r["params"], r["epochs"], round(r["train_time_s"] / 60, 1),
                   round(r["final_test_acc"] * 100, 2), round(r["infer_img_per_s"])])
    if tag == "bdh":
        sp += [["obrazy", s["layer"], round(s["x_active"] * 100, 1), round(s["y_active"] * 100, 1),
                round(s["xy_active"] * 100, 1)] for s in r["sparsity"]]
write("vision_curves.csv", ["model", "epoch", "train_min", "test_acc", "train_loss"], vcurves)
write("vision_final.csv", ["model", "params", "epochs", "train_min", "test_acc", "img_per_s"], vfinal)
write("bdh_sparsity.csv", ["domain", "layer", "x_active_pct", "y_active_pct", "xy_active_pct"], sp)

# Eq. (8) experiment: bdh.py (code) vs paper Eq. (8), two seeds each
e = load(os.path.join(RES, "eq8_analysis.json"))
if e:
    VAR = {"kod (bdh.py)": "Kod (bdh.py)", "praca, Eq. (8)": "Praca, Eq. (8)"}
    curves, final = [], []
    for r in e["runs"]:
        name = f"{VAR[r['variant']]}, ziarno {1 if r['seed'] == 1337 else 2}"
        for c in r["curve"]:
            curves.append([name, VAR[r["variant"]], c["step"], round(c["train_time_s"] / 60, 2), round(c["val"], 4)])
        final.append([VAR[r["variant"]], 1 if r["seed"] == 1337 else 2, round(r["final_val"], 4),
                      round(r["final_val"] / math.log(2), 3), round(r["train_time_s"] / 60, 1)])
    write("eq8_curves.csv", ["run", "variant", "step", "train_min", "val_loss"], curves)
    write("eq8_final.csv", ["variant", "seed", "val_loss", "bits_per_byte", "train_min"], final)
    rows = []
    for v, st in e["stats"].items():
        for i, (xa, ya, xn) in enumerate(st, 1):
            rows.append([VAR[v], i, round(xa * 100, 1), round(ya * 100, 1), round(xn, 2)])
    write("eq8_layers.csv", ["variant", "layer", "x_active_pct", "y_active_pct", "x_norm"], rows)
