"""Writes simulator/weights.js from a BDH checkpoint (state_dict of bdh.BDH / gpu.lm_models.BDHCode).

usage: python simulator/export_weights.py CHECKPOINT.pt "model description" "test prompt"
e.g.   python simulator/export_weights.py ~/bdh_ckpt/lm/bdh_xs_tinystories_seed1.pt \
           "BDH 1,6 mln parametrów, TinyStories (GPU, 10 000 kroków)" "Once upon a time, there was a"
Weights are stored as float16. The page re-runs the test prompt on load and compares its logits with the
PyTorch logits stored here (computed with the same float16-rounded weights).
"""
import base64
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bdh  # noqa: E402

ckpt, name, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
sd = torch.load(ckpt, map_location="cpu")
nh, D, N = sd["encoder"].shape
L = int(sys.argv[4]) if len(sys.argv) > 4 else 6
cfg = bdh.BDHConfig(n_layer=L, n_embd=D, n_head=nh, mlp_internal_dim_multiplier=N * nh // D, dropout=0.0)
sd16 = {k: (v.half().float() if k != "attn.freqs" else v) for k, v in sd.items()}
m = bdh.BDH(cfg)
m.load_state_dict(sd16)
m.eval()
with torch.no_grad():
    logits, _ = m(torch.tensor([list(prompt.encode())]))
b64 = lambda t: base64.b64encode(t.half().numpy().tobytes()).decode()  # noqa: E731
w = {"embed": b64(sd16["embed.weight"]), "Dx": b64(sd16["encoder"]), "Dy": b64(sd16["encoder_v"]),
     "E": b64(sd16["decoder"]), "head": b64(sd16["lm_head"])}
meta = {"nh": nh, "D": D, "N": N, "L": L, "name": name, "train_len": 256,
        "test": {"prompt": prompt, "logits": [[round(float(x), 5) for x in r] for r in logits[0]]}}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.js")
open(out, "w").write("window.BDH_W=" + json.dumps(w) + ";\nwindow.BDH_META=" + json.dumps(meta) + ";\n")
print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")
