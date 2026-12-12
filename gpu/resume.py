"""Training checkpoints for resuming an interrupted run (time limit, preemption, crash, manual scancel).

When a checkpoint is written:
  * every `every_min` minutes of training (default 10), overwriting the previous one (one file per run),
  * when SLURM is about to stop the job (SIGTERM at the time limit / scancel, or SIGUSR1 from --signal),
  * at the end: finish() writes the full final state (weights, optimiser, loss scaler, RNG states, step, log) to
    BDH_CKPT/final/<tag>.pt and removes the resume checkpoint, so a finished run can be inspected or extended.
Starting the same command again (same --tag) continues from the checkpoint. Location: BDH_CKPT/resume/<tag>.pt
"""
import os
import signal
import time

import torch

from common import CKPT


class Resumer:
    def __init__(self, tag, every_min=10.0, enabled=True):
        self.path = os.path.join(CKPT, "resume", f"{tag}.pt")
        self.every = every_min * 60
        self.enabled = enabled
        self.stop = False  # set by a signal: save and exit as soon as possible
        self.last = time.time()
        if enabled:
            for s in (signal.SIGTERM, signal.SIGUSR1):
                signal.signal(s, self._on_signal)

    def _on_signal(self, signum, frame):
        print(f"got signal {signum}: saving a checkpoint and stopping", flush=True)
        self.stop = True

    def load(self):
        if self.enabled and os.path.exists(self.path):
            st = torch.load(self.path, map_location="cpu", weights_only=False)
            print(f"resuming from {self.path}", flush=True)
            return st
        return None

    def due(self):
        return self.enabled and (self.stop or time.time() - self.last > self.every)

    def save(self, state):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.path)  # never leaves a half-written checkpoint
        self.last = time.time()
        print(f"checkpoint saved ({os.path.getsize(self.path) / 2**20:.0f} MB)", flush=True)

    def finish(self, state):
        final = os.path.join(CKPT, "final", os.path.basename(self.path))
        os.makedirs(os.path.dirname(final), exist_ok=True)
        torch.save(state, final + ".tmp")
        os.replace(final + ".tmp", final)
        print(f"final state saved to {final}", flush=True)
        if os.path.exists(self.path):
            os.remove(self.path)


def rng_state(*gens):
    st = {"torch": torch.get_rng_state(), "gens": [g.get_state() for g in gens]}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st, *gens):
    torch.set_rng_state(st["torch"])
    for g, s in zip(gens, st["gens"]):
        g.set_state(s)
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])
