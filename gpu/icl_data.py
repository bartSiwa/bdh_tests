"""Omniglot episodes for in-context learning (ICL). Nothing is downloaded: images are read from an existing
`omniglot-py` directory (BDH_VISION_ROOT, on GMUM /shared/sets/datasets) and cached once as 28x28 uint8 tensors.

Splits (by character = class):
  train  964 background characters minus the validation ones, x4 rotations (0/90/180/270) as separate classes
  val    96 background characters (10%, fixed seed), no rotations: model selection and learning curves
  test   659 characters of the 20 evaluation alphabets, never seen in training
Each class has 20 drawings (by 20 different people).

An episode: N classes, K drawings each, every class gets a random label from a pool of NLAB=20 symbols (new labels in
every episode, so a label means nothing outside its episode). The N*K (image, label) pairs come in random order, then
a query: a different drawing of one of the N classes (chosen uniformly). Tokens: img, lab, img, lab, ..., img(query).
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CKPT, VISION_ROOT  # noqa: E402

NLAB = 20      # label pool
DRAW = 20      # drawings per class
IMG = 28


def _read_split(root, split):
    from PIL import Image
    base = os.path.join(root, "omniglot-py", split)
    if not os.path.isdir(base):
        sys.exit(f"{base} not found: set BDH_VISION_ROOT to the directory that contains omniglot-py (no download)")
    classes, names = [], []
    for alpha in sorted(os.listdir(base)):
        for ch in sorted(os.listdir(os.path.join(base, alpha))):
            d = os.path.join(base, alpha, ch)
            files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
            imgs = [np.asarray(Image.open(os.path.join(d, f)).convert("L").resize((IMG, IMG), Image.LANCZOS))
                    for f in files]
            classes.append(255 - np.stack(imgs))  # strokes bright, background 0
            names.append(f"{alpha}/{ch}")
    return torch.from_numpy(np.stack(classes)).to(torch.uint8), names  # (C, 20, 28, 28)


def load(root=None):
    """Returns dict with uint8 tensors 'background' (964,20,28,28) and 'evaluation' (659,20,28,28)."""
    root = root or VISION_ROOT
    cache = os.path.join(CKPT, "omniglot28.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    out = {}
    for split in ("images_background", "images_evaluation"):
        x, names = _read_split(root, split)
        out[split.split("_")[1]] = x
        out[split.split("_")[1] + "_names"] = names
    os.makedirs(CKPT, exist_ok=True)
    tmp = f"{cache}.{os.getpid()}.tmp"  # several jobs may build the cache at once: write, then rename atomically
    torch.save(out, tmp)
    os.replace(tmp, cache)
    return out


def splits(data, val_frac=0.1, seed=0):
    bg = data["background"]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(bg), generator=g)
    nv = int(round(val_frac * len(bg)))
    val, tr = bg[perm[:nv]], bg[perm[nv:]]
    tr = torch.cat([torch.rot90(tr, k, dims=(2, 3)) for k in range(4)])  # rotations as new classes
    return {"train": tr, "val": val, "test": data["evaluation"]}


class Episodes:
    """Samples batches of episodes on `dev`. All episodes of one batch share N and K."""

    def __init__(self, classes, dev, augment=False):
        self.x = classes.to(dev)  # (C, 20, 28, 28) uint8
        self.dev, self.augment = dev, augment

    def sample(self, B, N, K, gen, all_queries=False):
        """all_queries=False: one query (a random class). True: N queries, one new drawing of every class, in random
        order, appended after the context (used by the 'fused' layout)."""
        C, dev = self.x.size(0), self.dev
        assert N <= NLAB and K + 1 <= DRAW
        cls = torch.argsort(torch.rand(B, C, device=dev, generator=gen), 1)[:, :N]           # (B, N) distinct classes
        draws = torch.argsort(torch.rand(B, N, DRAW, device=dev, generator=gen), 2)[:, :, :K + 1]  # distinct drawings
        labels = torch.argsort(torch.rand(B, NLAB, device=dev, generator=gen), 1)[:, :N]     # (B, N) label per class
        # context: N*K pairs in random order
        ci = torch.arange(N, device=dev).repeat_interleave(K).expand(B, -1)                 # class slot of each pair
        ki = torch.arange(K, device=dev).repeat(N).expand(B, -1)
        order = torch.argsort(torch.rand(B, N * K, device=dev, generator=gen), 1)
        ci, ki = ci.gather(1, order), ki.gather(1, order)
        if all_queries:
            q = torch.argsort(torch.rand(B, N, device=dev, generator=gen), 1)               # every class once
        else:
            q = torch.randint(0, N, (B, 1), device=dev, generator=gen)                      # query class slot
        slot = torch.cat([ci, q], 1)                                                        # (B, NK+nq)
        draw_i = torch.cat([ki, torch.full_like(q, K)], 1)                                  # query: drawing K (unused)
        b = torch.arange(B, device=dev)[:, None]
        imgs = self.x[cls[b, slot], draws[b, slot, draw_i]]                                 # (B, NK+1, 28, 28)
        lab = labels[b, slot]                                                               # (B, NK+1)
        # loss on images whose class already appeared earlier in the sequence (their label is inferable) + query
        T = slot.size(1)
        cnt = torch.zeros(B, N, dtype=torch.long, device=dev)
        prior = torch.zeros(B, T, dtype=torch.long, device=dev)                             # earlier examples of class
        for t in range(T):
            prior[:, t] = cnt[b[:, 0], slot[:, t]]
            if t < N * K:
                cnt[b[:, 0], slot[:, t]] += 1
        seen = prior > 0
        if all_queries:  # context tokens carry their own label in this layout: loss on the queries only
            seen[:, :N * K] = False
        imgs = imgs.float() / 255.0
        if self.augment:
            imgs = shift(imgs, gen)
        return imgs, lab, seen, prior


def shift(x, gen, pad=2):
    """random translation of every image by up to `pad` pixels"""
    B, T, H, W = x.shape
    xp = torch.nn.functional.pad(x.view(B * T, 1, H, W), (pad,) * 4)
    dev = x.device
    oy = torch.randint(0, 2 * pad + 1, (B * T,), device=dev, generator=gen)
    ox = torch.randint(0, 2 * pad + 1, (B * T,), device=dev, generator=gen)
    r = (oy[:, None] + torch.arange(H, device=dev))[:, :, None]
    c = (ox[:, None] + torch.arange(W, device=dev))[:, None, :]
    out = xp[torch.arange(B * T, device=dev)[:, None, None], 0, r, c]
    return out.view(B, T, H, W)
