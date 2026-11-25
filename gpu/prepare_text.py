"""Download text corpora and store them as raw bytes (byte-level LM, vocab 256): DATA/text/<name>/{train,val,test}.bin

usage: python gpu/prepare_text.py [shakespeare enwik8 text8 wikitext103 owt10k ...]   (default: all)

  shakespeare  tiny Shakespeare (1.1 MB), 90/10 split as in the CPU runs (val = test)
  enwik8       first 1e8 bytes of Wikipedia XML; standard 90M / 5M / 5M split
  text8        cleaned enwik9 prefix (lowercase a-z + space); standard 90M / 5M / 5M split
  wikitext103  WikiText-103 raw (HF datasets: Salesforce/wikitext, wikitext-103-raw-v1), UTF-8 bytes
  owt10k       10k OpenWebText documents (HF: stas/openwebtext-10k), 95/5 split (val = test)
If a machine has no internet, put the files under DATA/text/<name>/ by hand (see README).
"""
import io
import os
import sys
import urllib.request
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA  # noqa: E402

OUT = os.path.join(DATA, "text")


def save(name, **splits):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    for k, b in splits.items():
        np.frombuffer(b, dtype=np.uint8).tofile(os.path.join(d, f"{k}.bin"))
        print(f"{name}/{k}.bin {len(b) / 1e6:.1f} MB")


def fetch(url):
    print("download", url)
    with urllib.request.urlopen(url) as r:
        return r.read()


def shakespeare():
    b = fetch("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt")
    s = int(0.9 * len(b))
    save("shakespeare", train=b[:s], val=b[s:], test=b[s:])


def mahoney(name):
    z = zipfile.ZipFile(io.BytesIO(fetch(f"http://mattmahoney.net/dc/{name}.zip")))
    b = z.read(name)[:100_000_000]
    save(name, train=b[:90_000_000], val=b[90_000_000:95_000_000], test=b[95_000_000:])


def wikitext103():
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    j = lambda split: "".join(ds[split]["text"]).encode("utf-8")  # noqa: E731
    save("wikitext103", train=j("train"), val=j("validation"), test=j("test"))


def owt10k():
    from datasets import load_dataset
    ds = load_dataset("stas/openwebtext-10k", split="train")
    b = "\n\n".join(ds["text"]).encode("utf-8")
    s = int(0.95 * len(b))
    save("owt10k", train=b[:s], val=b[s:], test=b[s:])


JOBS = {"shakespeare": shakespeare, "enwik8": lambda: mahoney("enwik8"), "text8": lambda: mahoney("text8"),
        "wikitext103": wikitext103, "owt10k": owt10k}

if __name__ == "__main__":
    for n in sys.argv[1:] or JOBS:
        if os.path.exists(os.path.join(OUT, n, "test.bin")):
            print(n, "already there")
            continue
        try:
            JOBS[n]()
        except Exception as e:  # keep going; report what failed
            print(f"!! {n} failed: {e!r}")
