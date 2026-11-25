"""Turns LOCAL copies of text corpora into byte files for byte-level LM (vocab 256). Never downloads anything.

usage (give only the corpora you have; paths point at the existing dataset directory on the server):
  python gpu/prepare_text.py --enwik8 /datasets/enwik8 --text8 /datasets/text8 \
                             --wikitext103 /datasets/wikitext-103-raw --shakespeare /datasets/tinyshakespeare/input.txt
output: BDH_TEXT_ROOT (default ./data/text)/<name>/{train,val,test}.bin; the source files are only read.

  --enwik8 / --text8   the raw file (100M+ bytes) or its .zip; standard split 90M / 5M / 5M
  --wikitext103        a directory with wiki.{train,valid,test}.raw (official raw release), or a dataset saved
                       with HF `save_to_disk`, or an HF cache/dataset directory with parquet files
  --shakespeare        input.txt; 90/10 split as in the CPU runs (val = test)
  --owt DIR_OR_FILE    any plain-text corpus (file or directory of .txt files); 95/5 split (val = test)
"""
import argparse
import glob
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TEXT_ROOT  # noqa: E402


def save(name, **splits):
    d = os.path.join(TEXT_ROOT, name)
    os.makedirs(d, exist_ok=True)
    for k, b in splits.items():
        np.frombuffer(b, dtype=np.uint8).tofile(os.path.join(d, f"{k}.bin"))
        print(f"{name}/{k}.bin {len(b) / 1e6:.1f} MB")


def read_raw(path, member):
    if zipfile.is_zipfile(path):
        return zipfile.ZipFile(path).read(member)
    return open(path, "rb").read()


def mahoney(name, path):
    b = read_raw(path, name)[:100_000_000]
    assert len(b) == 100_000_000, f"{path}: expected 1e8 bytes, got {len(b)}"
    save(name, train=b[:90_000_000], val=b[90_000_000:95_000_000], test=b[95_000_000:])


def wikitext103(path):
    raw = {k: os.path.join(path, f"wiki.{k}.raw") for k in ("train", "valid", "test")}
    if all(os.path.exists(f) for f in raw.values()):
        r = {k: open(f, "rb").read() for k, f in raw.items()}
        return save("wikitext103", train=r["train"], val=r["valid"], test=r["test"])
    import datasets
    if os.path.exists(os.path.join(path, "dataset_dict.json")):
        ds = datasets.load_from_disk(path)
    else:
        files = {k: sorted(glob.glob(os.path.join(path, "**", f"{k}*.parquet"), recursive=True))
                 for k in ("train", "validation", "test")}
        if not all(files.values()):
            sys.exit(f"{path}: no wiki.*.raw, no save_to_disk dataset, no parquet files found")
        ds = datasets.load_dataset("parquet", data_files=files)
    j = lambda s: "".join(ds[s]["text"]).encode("utf-8")  # noqa: E731
    save("wikitext103", train=j("train"), val=j("validation"), test=j("test"))


def plain(name, path, frac):
    files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*.txt"), recursive=True))
    b = b"\n\n".join(open(f, "rb").read() for f in files)
    s = int(frac * len(b))
    save(name, train=b[:s], val=b[s:], test=b[s:])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("enwik8", "text8", "wikitext103", "shakespeare", "owt"):
        p.add_argument(f"--{k}")
    a = p.parse_args()
    if not any(vars(a).values()):
        sys.exit(__doc__)
    if a.enwik8:
        mahoney("enwik8", a.enwik8)
    if a.text8:
        mahoney("text8", a.text8)
    if a.wikitext103:
        wikitext103(a.wikitext103)
    if a.shakespeare:
        plain("shakespeare", a.shakespeare, 0.9)
    if a.owt:
        plain("owt", a.owt, 0.95)
