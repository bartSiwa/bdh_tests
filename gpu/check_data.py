"""Checks that the datasets of the current (small) plan are present locally; never downloads.

usage: python3 gpu/check_data.py [--all]     --all also checks the corpora/datasets of the larger phases
"""
import os
import sys

import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TEXT_ROOT, VISION_ROOT  # noqa: E402
from plan import LM_DATA, VIS_DATA  # noqa: E402

bad = 0
ts = os.environ.get("BDH_TINYSTORIES", "/shared/sets/datasets/tinystories")
for f in ("TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"):
    p = os.path.join(ts, f)
    ok = os.path.exists(p)
    print(f"text   {f:30s} {'ok (%.0f MB)' % (os.path.getsize(p) / 1e6) if ok else 'MISSING: ' + p}")
    bad += not ok
if "--all" in sys.argv:
    for d in LM_DATA:
        ok = all(os.path.exists(os.path.join(TEXT_ROOT, d, f"{k}.bin")) for k in ("train", "val", "test"))
        print(f"text   {d:30s} {'ok' if ok else 'MISSING (gpu/prepare_text.py --' + d + ' PATH)'}")
        bad += not ok
TV = {"mnist": torchvision.datasets.MNIST, "fashion": torchvision.datasets.FashionMNIST,
      "cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}
for d in (VIS_DATA if "--all" in sys.argv else ["cifar10"]):
    try:
        if d == "svhn":
            n = sum(len(torchvision.datasets.SVHN(VISION_ROOT, split=s, download=False)) for s in ("train", "test"))
        else:
            n = sum(len(TV[d](VISION_ROOT, train=t, download=False)) for t in (True, False))
        print(f"vision {d:30s} ok ({n} images)")
    except Exception as e:
        print(f"vision {d:30s} MISSING under {VISION_ROOT}: {e}")
        bad += 1
print("all data present" if not bad else f"{bad} dataset(s) missing; set BDH_VISION_ROOT / BDH_TINYSTORIES")
sys.exit(1 if bad else 0)
