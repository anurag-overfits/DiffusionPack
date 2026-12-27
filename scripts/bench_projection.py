#!/usr/bin/env python
"""
Benchmark EMS projection implementations: reference vs vectorized (vs CUDA once it exists).

Rows = instances x candidates, i.e. the "16-32 candidates, several instances at once" regime.
Timing is wall-clock with warm-up and (on CUDA) explicit synchronization; each cell is the median
of --repeat runs.

  python scripts/bench_projection.py
  python scripts/bench_projection.py --instances 1 4 16 --candidates 16 32 --n 16 32 --device cuda
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from parity import make_batch  # noqa: E402

from BPP_experiments.inference import projections as P  # noqa: E402


def get_impls(device):
    impls = {
        "reference (CPU)": lambda c, d: P.ProjectionsThroughEMS().project_cuboids_2(c, d, {}),
        "vectorized": lambda c, d: P.ProjectionsThroughEMSVectorized().project_cuboids_2(c, d, {}),
    }
    if hasattr(P, "ProjectionsThroughEMSCuda") and device == "cuda":
        impls["cuda kernel"] = lambda c, d: P.ProjectionsThroughEMSCuda().project_cuboids_2(c, d, {})
    return impls


def timeit(fn, c, d, device, repeat, warmup=1):
    def once():
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn(c.clone(), d.clone())
        if device == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1e3

    for _ in range(warmup):
        once()
    return statistics.median(once() for _ in range(repeat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--candidates", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--n", type=int, nargs="+", default=[16, 32], help="cuboids per instance")
    ap.add_argument("--kind", default="rsd", choices=["grid", "rsd", "continuous", "overfull"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--skip-reference", action="store_true", help="the CPU reference is slow at large row counts")
    args = ap.parse_args()

    impls = get_impls(args.device)
    if args.skip_reference:
        impls.pop("reference (CPU)")
    print(f"device={args.device} torch={torch.__version__} kind={args.kind}")
    head = f"{'N':>3} {'inst':>4} {'cand':>4} {'rows':>5} | " + " | ".join(f"{k:>16}" for k in impls) + " | per-row ms (best)"
    print(head)
    print("-" * len(head))
    for n in args.n:
        for inst in args.instances:
            for cand in args.candidates:
                rows = inst * cand
                # each instance has its own dims; its `cand` candidates share them (as in inference)
                parts = [make_batch(args.kind, n, rows=1, seed=1000 * i + n) for i in range(inst)]
                dims = torch.cat([d.expand(cand, -1, -1) for _, d in parts])
                cents = torch.cat([make_batch(args.kind, n, rows=cand, seed=77 + i)[0] for i in range(inst)])
                cents, dims = cents.to(args.device), dims.to(args.device)
                times = {k: timeit(f, cents, dims, args.device, args.repeat) for k, f in impls.items()}
                best = min(times.values())
                print(f"{n:>3} {inst:>4} {cand:>4} {rows:>5} | "
                      + " | ".join(f"{t:>13.1f} ms" for t in times.values()) + f" | {best / rows:.3f}")


if __name__ == "__main__":
    main()
