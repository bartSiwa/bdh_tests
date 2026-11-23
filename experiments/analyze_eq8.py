"""Compare bdh.py (code) vs paper Eq. (8) variant after training: loss (2 seeds), sparsity, x norm, long context."""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
from train_compare import DATA, SPLIT, make  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")


def load(name, tag):
    m = make(name)
    m.load_state_dict(torch.load(os.path.join(ROOT, "experiments", "ckpt", f"{tag}.pt")))
    return m.eval()


@torch.no_grad()
def code_stats(m, idx):
    """Re-run bdh.BDH forward, collecting per-layer stats (same ops as bdh.py)."""
    C = m.config
    B, T = idx.shape
    D, nh = C.n_embd, C.n_head
    N = D * C.mlp_internal_dim_multiplier // nh
    x = m.ln(m.embed(idx).unsqueeze(1))
    out = []
    for _ in range(C.n_layer):
        xs = F.relu(x @ m.encoder)
        a = m.ln(m.attn(Q=xs, K=xs, V=x))
        ys = F.relu(a @ m.encoder_v) * xs
        out.append(((xs > 0).float().mean().item(), (ys > 0).float().mean().item(),
                    xs.norm(dim=-1).mean().item()))
        x = m.ln(x + m.ln(ys.transpose(1, 2).reshape(B, 1, T, N * nh) @ m.decoder))
    return out


@torch.no_grad()
def long_ctx(m, T=2048, n=6):
    buckets = torch.zeros(T)
    for k in range(n):
        s = torch.from_numpy(DATA[SPLIT + k * 15000:SPLIT + k * 15000 + T + 1].astype("int64"))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, _ = m(s[:-1].unsqueeze(0))
        buckets += F.cross_entropy(logits[0].float(), s[1:], reduction="none")
    buckets /= n
    return {f"{a}-{b}": buckets[a:b].mean().item() for a, b in ((0, 256), (256, 512), (512, 1024), (1024, 2048))}


if __name__ == "__main__":
    R = {"runs": []}
    for tag, label, seed in (("bdh_800", "kod (bdh.py)", 1337), ("bdh_800_s2", "kod (bdh.py)", 2),
                             ("bdh_eq8_800", "praca, Eq. (8)", 1337), ("bdh_eq8_800_s2", "praca, Eq. (8)", 2)):
        p = os.path.join(RES, f"{tag}.json")
        if os.path.exists(p):
            r = json.load(open(p))
            R["runs"].append({"tag": tag, "variant": label, "seed": seed, "final_val": r["final_val"],
                              "train_time_s": r["train_time_s"], "curve": r["curve"]})
    idx = torch.from_numpy(DATA[SPLIT + 5000:SPLIT + 5000 + 4 * 256].astype("int64")).view(4, 256)
    code, eq8 = load("bdh", "bdh_800"), load("bdh_eq8", "bdh_eq8_800")
    R["stats"] = {"kod (bdh.py)": code_stats(code, idx)}
    with torch.no_grad():
        _, _, st = eq8(idx, return_stats=True)
    R["stats"]["praca, Eq. (8)"] = st
    R["long_context"] = {"kod (bdh.py)": long_ctx(code), "praca, Eq. (8)": long_ctx(eq8)}
    for k, v in R["stats"].items():
        print(k, [tuple(round(a, 3) for a in s) for s in v])
    print(R["long_context"])
    for r in R["runs"]:
        print(r["tag"], round(r["final_val"], 4), round(r["train_time_s"] / 60, 1))
    json.dump(R, open(os.path.join(RES, "eq8_analysis.json"), "w"), indent=1)
