"""Shared helpers for the experiment runners: model / data loading and a resumable
JSON-lines result store (one line per finished unit of work, so every runner can be
interrupted and restarted, or sharded over several processes)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

BENCH_DIR = os.path.join(ROOT, "benchmarks")
CKPT_DIR = os.path.join(ROOT, "ckpt")
RESULTS_DIR = os.path.join(ROOT, "results")
SEEDS = [0, 1, 42, 84, 99]
DATASETS = {  # name -> (file pattern, checkpoint)
    "CSD-16": ("BM16_seed{seed}.pickle", "16_final"),
    "CSD-32": ("BM32_seed{seed}.pickle", "32_final"),
    "RSD-16": ("RSD_16_seed{seed}.pickle", "16_final"),
    "RSD-32": ("RSD_32_seed{seed}.pickle", "32_final"),
}


# The denoiser does not scale beyond a few CPU threads; shard instead (see --shard).
torch.set_num_threads(int(os.environ.get("BPP_THREADS", "4")))


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


_MODELS = {}


def get_model(name: str, device: str):
    """name: '16_final' | '32_final'. Separate checkpoints for <=16 and 17-32 items."""
    from BPP_experiments.inference.inference_utils import load_model

    key = (name, device)
    if key not in _MODELS:
        d = os.path.join(CKPT_DIR, name)
        with contextlib.redirect_stdout(io.StringIO()):
            _MODELS[key] = load_model(d, os.path.join(d, f"{name}.pth"), device=device)
    return _MODELS[key]


def model_for(n_items: int) -> str:
    return "16_final" if n_items <= 16 else "32_final"


_DATA = {}


def load_dataset(dataset: str, seed: int):
    path = os.path.join(BENCH_DIR, DATASETS[dataset][0].format(seed=seed))
    if path not in _DATA:
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        _DATA[path] = d["data"] if isinstance(d, dict) else d
    return _DATA[path]


def instance_dims(dataset: str, seed: int, idx: int) -> torch.Tensor:
    return torch.tensor(np.asarray(load_dataset(dataset, seed)[idx])[:, 1, :], dtype=torch.float32)


class ResultStore:
    def __init__(self, name: str):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        self.path = os.path.join(RESULTS_DIR, name + ".jsonl")
        self.done = set()
        for row in self.rows():
            self.done.add(row["key"])

    def rows(self):
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # a line cut short by an interrupted run
        return out

    def add(self, key: str, row: dict):
        row = dict(row, key=key)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        self.done.add(key)


class Timer:
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.dt = time.perf_counter() - self.t0


def shard(items, spec: str):
    """spec 'i/n' -> every n-th item starting at i."""
    i, n = (int(x) for x in spec.split("/"))
    return [x for k, x in enumerate(items) if k % n == i]
