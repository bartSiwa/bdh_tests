"""Prints the lines of a queue file whose result JSON does not exist yet (finished jobs are never re-run)."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = {"grokking.py": "grok", "train_vision.py": "vision", "train_lm.py": "lm", "modular_icl.py": "modular",
               "train_icl.py": "icl", "compose_icl.py": "compose"}
for line in open(sys.argv[1]):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    tag = re.search(r"--tag (\S+)", line)
    out = re.search(r"--out (\S+)", line)
    if out is None:
        out = next((v for k, v in DEFAULT_OUT.items() if k in line), "lm")
    else:
        out = out.group(1)
    if tag and os.path.exists(os.path.join(ROOT, "gpu", "results", out, tag.group(1) + ".json")):
        continue
    print(line)
