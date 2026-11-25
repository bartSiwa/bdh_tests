"""Checks that every dataset the plan uses is present locally (never downloads). Exit code 1 if something is missing."""
import os
import sys

import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TEXT_ROOT, VISION_ROOT  # noqa: E402
from plan import LM_DATA, VIS_DATA  # noqa: E402

bad = 0
for d in LM_DATA + ["shakespeare"]:
    ok = all(os.path.exists(os.path.join(TEXT_ROOT, d, f"{k}.bin")) for k in ("train", "val", "test"))
    print(f"text   {d:12s} {'ok' if ok else 'MISSING (gpu/prepare_text.py --' + d + ' PATH)'}")
    bad += not ok
TV = {"mnist": torchvision.datasets.MNIST, "fashion": torchvision.datasets.FashionMNIST,
      "cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}
for d in VIS_DATA:
    try:
        if d == "svhn":
            n = sum(len(torchvision.datasets.SVHN(VISION_ROOT, split=s, download=False)) for s in ("train", "test"))
        else:
            n = sum(len(TV[d](VISION_ROOT, train=t, download=False)) for t in (True, False))
        print(f"vision {d:12s} ok ({n} images)")
    except Exception as e:
        print(f"vision {d:12s} MISSING under {VISION_ROOT}: {e}")
        bad += 1
print("all data present" if not bad else f"{bad} dataset(s) missing; set BDH_VISION_ROOT / BDH_TEXT_ROOT")
sys.exit(1 if bad else 0)
