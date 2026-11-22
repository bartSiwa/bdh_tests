"""Post-training analysis of the trained checkpoints.

1. BDH recurrent form (slide 18) == parallel form of bdh.py  -> exactness check
2. Activation sparsity of BDH neurons (x, y, x*y) per layer
3. Inference memory: BDH fixed state vs GPT-2 KV cache vs LSTM state
4. Per-token generation latency: BDH recurrent vs GPT-2 with KV cache
5. Context length beyond training (256): BDH / LSTM (GPT-2 has learned positions -> cannot)
6. Samples
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
import bdh  # noqa: E402
from bdh import Attention  # noqa: E402
from train_compare import DATA, SPLIT, make  # noqa: E402

torch.manual_seed(0)
R = {}


def load(name, tag):
    m = make(name)
    m.load_state_dict(torch.load(os.path.join(ROOT, "experiments", "ckpt", f"{tag}.pt")))
    return m.eval()


def val_seq(start, length):
    return torch.from_numpy(DATA[SPLIT + start:SPLIT + start + length].astype("int64"))


# --------------------------------------------------------------- BDH recurrent
class BDHRecurrent:
    """Token-by-token BDH with a fixed state rho[l]: (nh, N, D) per layer."""

    def __init__(self, m: bdh.BDH):
        self.m, C = m, m.config
        self.nh, self.D = C.n_head, C.n_embd
        self.N = C.mlp_internal_dim_multiplier * self.D // self.nh
        self.L = C.n_layer
        self.freqs = m.attn.freqs.view(self.N)
        self.reset()
        self.stats = None

    def reset(self):
        self.rho = [torch.zeros(self.nh, self.N, self.D) for _ in range(self.L)]
        self.t = 0

    @torch.no_grad()
    def step(self, tok):
        m = self.m
        x = m.ln(m.embed.weight[tok])  # (D,)
        phases = float(self.t) * self.freqs
        for l in range(self.L):
            xs = F.relu(torch.einsum("d,hdn->hn", x, m.encoder))  # (nh, N) positive, sparse
            q = Attention.rope(phases.view(1, -1), xs)  # same rotation for key and query
            a = torch.einsum("hn,hnd->hd", q, self.rho[l])  # READ  (uses tokens < t)
            self.rho[l] += torch.einsum("hn,d->hnd", q, x)  # WRITE (Hebbian outer product)
            a = m.ln(a)
            ys = F.relu(torch.einsum("hd,hdn->hn", a, m.encoder_v))
            xy = xs * ys
            if self.stats is not None:
                s = self.stats[l]
                s[0] += (xs > 0).float().mean().item()
                s[1] += (ys > 0).float().mean().item()
                s[2] += (xy > 0).float().mean().item()
                s[3] += 1
            y = m.ln(xy.reshape(-1) @ m.decoder)
            x = m.ln(x + y)
        self.t += 1
        return x @ m.lm_head


def check_recurrent(m):
    seq = val_seq(0, 200)
    with torch.no_grad():
        par, _ = m(seq.unsqueeze(0))
    rec = BDHRecurrent(m)
    out = torch.stack([rec.step(t) for t in seq])
    diff = (par[0] - out).abs().max().item()
    agree = (par[0].argmax(-1) == out.argmax(-1)).float().mean().item()
    R["recurrent_equivalence"] = {"tokens": len(seq), "max_abs_logit_diff": diff,
                                  "argmax_agreement": agree,
                                  "logit_scale": par.abs().max().item()}
    print("recurrent vs parallel:", R["recurrent_equivalence"])


def sparsity(m):
    rec = BDHRecurrent(m)
    rec.stats = [[0.0, 0.0, 0.0, 0] for _ in range(rec.L)]
    for t in val_seq(5000, 400):
        rec.step(t)
    R["bdh_sparsity"] = [{"layer": l, "x_active": s[0] / s[3], "y_active": s[1] / s[3],
                          "xy_active": s[2] / s[3]} for l, s in enumerate(rec.stats)]
    R["bdh_neurons"] = rec.nh * rec.N
    for r in R["bdh_sparsity"]:
        print(r)
    return rec


# --------------------------------------------------------------- GPT-2 KV cache
@torch.no_grad()
def gpt_step_cached(g, tok, pos, cache):
    x = g.wte.weight[tok] + g.wpe.weight[pos]
    x = x.view(1, 1, -1)
    for i, b in enumerate(g.blocks):
        D = x.size(-1)
        q, k, v = b.qkv(b.ln1(x)).split(D, dim=2)
        sh = lambda t: t.view(1, 1, b.nh, D // b.nh).transpose(1, 2)  # noqa: E731
        q, k, v = sh(q), sh(k), sh(v)
        if cache[i] is not None:
            k = torch.cat([cache[i][0], k], 2)
            v = torch.cat([cache[i][1], v], 2)
        cache[i] = (k, v)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + b.proj(y.transpose(1, 2).reshape(1, 1, D))
        x = x + b.fc2(F.gelu(b.fc(b.ln2(x))))
    return g.head(g.ln_f(x))[0, 0]


def latency(bdh_m, gpt_m):
    torch.set_num_threads(1)  # per-token latency, single core, like an edge device
    rec = BDHRecurrent(bdh_m)
    seq = val_seq(100, 256)
    t = time.time()
    for tok in seq:
        rec.step(tok)
    bdh_ms = (time.time() - t) / len(seq) * 1e3
    cache = [None] * len(gpt_m.blocks)
    t = time.time()
    for p, tok in enumerate(seq):
        gpt_step_cached(gpt_m, tok, p, cache)
    gpt_ms = (time.time() - t) / len(seq) * 1e3
    torch.set_num_threads(4)
    R["latency_ms_per_token_1thread"] = {"bdh_recurrent": bdh_ms, "gpt2_kv_cache_T256": gpt_ms}
    print(R["latency_ms_per_token_1thread"])


def memory(bdh_m, gpt_m, lstm_m):
    C = bdh_m.config
    N = C.mlp_internal_dim_multiplier * C.n_embd // C.n_head
    bdh_state = C.n_layer * C.n_head * N * C.n_embd
    L, d = len(gpt_m.blocks), gpt_m.wte.weight.shape[1]
    kv_per_tok = 2 * L * d
    lstm_state = 2 * lstm_m.lstm.num_layers * lstm_m.lstm.hidden_size
    R["inference_state_floats"] = {
        "bdh_fixed": bdh_state, "gpt2_kv_per_token": kv_per_tok,
        "gpt2_kv_at": {T: kv_per_tok * T for T in (256, 1024, 4096, 32768)},
        "breakeven_tokens": bdh_state / kv_per_tok, "lstm_fixed": lstm_state}
    # per-token MACs (dominant terms)
    nh = C.n_head
    bdh_macs = C.n_layer * nh * N * C.n_embd * 5  # enc, enc_v, dec, read, write
    gpt_params_macs = 12 * L * d * d
    R["macs_per_token"] = {"bdh": bdh_macs, "gpt2_at_T": {
        T: gpt_params_macs + 2 * L * d * T for T in (256, 1024, 4096, 32768)}}
    print(R["inference_state_floats"], R["macs_per_token"])


@torch.no_grad()
def long_context(bdh_m, lstm_m):
    """Mean loss per position bucket on 2048-byte windows (trained on 256)."""
    out = {}
    T, n = 2048, 6
    for name, m in (("bdh", bdh_m), ("lstm", lstm_m)):
        buckets = torch.zeros(T)
        for k in range(n):
            s = val_seq(k * 15000, T + 1)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits, _ = m(s[:-1].unsqueeze(0))
            buckets += F.cross_entropy(logits[0].float(), s[1:], reduction="none")
        buckets /= n
        out[name] = {f"{a}-{b}": buckets[a:b].mean().item()
                     for a, b in ((0, 256), (256, 512), (512, 1024), (1024, 2048))}
    R["loss_by_position_trained_on_256"] = out
    print(out)


@torch.no_grad()
def samples(models):
    prompt = "ROMEO:\n"
    R["samples"] = {}
    for name, m in models.items():
        torch.manual_seed(7)
        idx = torch.tensor([list(prompt.encode())])
        for _ in range(240):
            logits, _ = m(idx[:, -256:])
            p = F.softmax(logits[0, -1] / 0.8, -1)
            idx = torch.cat([idx, torch.multinomial(p, 1).view(1, 1)], 1)
        R["samples"][name] = bytes(idx[0].tolist()).decode(errors="replace")
        print(f"--- {name}\n{R['samples'][name]}\n")


if __name__ == "__main__":
    b = load("bdh", "bdh_800")
    g = load("gpt2", "gpt2_800")
    ls = load("lstm", "lstm_800")
    check_recurrent(b)
    sparsity(b)
    memory(b, g, ls)
    latency(b, g)
    long_context(b, ls)
    samples({"bdh": b, "gpt2": g, "lstm": ls,
             "gpt2_equal_time": load("gpt2", "gpt2_equal_time")})
    with open(os.path.join(ROOT, "experiments", "results", "analysis.json"), "w") as f:
        json.dump(R, f, indent=1)
