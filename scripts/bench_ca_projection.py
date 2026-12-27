"""
Constraint-aware (hard preference) post-diffusion path: CA-P_C + constraint-aware stabilization, before vs after.

  before : constrained AND free phase on the CPU (BPP_CA_CUDA=0), torch stabilization (BPP_STAB_CUDA=0)
  after  : constrained phase on the CPU, free phase + stabilization as CUDA kernels

The rule itself is a CPU Python function in both cases, so CPU workers (a process pool over candidates)
are shared by both; --workers sets how many.

  python scripts/bench_ca_projection.py --n 16 32 --candidates 16 32 --workers 1 4
"""
import argparse
import multiprocessing as mp
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from conftest import random_dims  # noqa: E402
from test_ca_projection import RULES  # noqa: E402

from BPP_experiments.inference import pipeline as P  # noqa: E402
from BPP_experiments.inference.ca_projection import ca_project  # noqa: E402
from BPP_experiments.preferences.rules import RuleSpec  # noqa: E402


def run(spec, cents, dims, pool, ca_cuda, stab_cuda):
    os.environ["BPP_CA_CUDA"] = "1" if ca_cuda else "0"
    os.environ["BPP_STAB_CUDA"] = "1" if stab_cuda else "0"
    P._CUDA_EMS_OK = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c, m, sat, imm = ca_project(cents, dims, spec, pool=pool, require_support=True)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    fin = P.finalize(c, dims, m, immovable=imm)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (c, m, sat, imm, fin)


def med(fn, repeat):
    fn()
    r = [fn() for _ in range(repeat)]
    return [statistics.median(x[i] for x in r) for i in range(2)], r[-1][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--candidates", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--rules", nargs="+", default=["ground", "mixed", "k_on_floor"])
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    pools = {w: (ctx.Pool(w) if w > 1 else None) for w in a.workers}
    print(f"ms, median of {a.repeat}; ca = ca_project, fin = finalize(immovable)   (cuda: {torch.cuda.get_device_name(0)})")
    print(f"{'rule':11s} {'N':>3} {'B':>3} {'wk':>2} | {'before ca':>9} {'fin':>6} {'total':>7} | {'after ca':>8} {'fin':>5} {'total':>6} | {'speedup':>7}")
    print("-" * 92)
    for name in a.rules:
        spec = RuleSpec(RULES[name])
        for n in a.n:
            dims = random_dims(n, 0).clamp(max=0.3)
            dims[[2, 3, 4]] = 0.2
            dims[[6, 8, 9]] = 0.3
            for B in a.candidates:
                cents = P.uniform_centroids(dims, B, "cpu", 0)
                d = dims[None].repeat(B, 1, 1)
                cents = spec.build()(cents, d).cuda()
                d = d.cuda()
                for w, pool in pools.items():
                    (b_ca, b_fin), rb = med(lambda: run(spec, cents, d, pool, False, False), a.repeat)
                    (a_ca, a_fin), ra = med(lambda: run(spec, cents, d, pool, True, True), a.repeat)
                    same = all(torch.equal(x, y) for x, y in zip(rb[:4], ra[:4])) and torch.equal(rb[4].centroids, ra[4].centroids)
                    print(f"{name:11s} {n:>3} {B:>3} {w:>2} | {b_ca:>9.1f} {b_fin:>6.1f} {b_ca + b_fin:>7.1f} | "
                          f"{a_ca:>8.1f} {a_fin:>5.1f} {a_ca + a_fin:>6.1f} | {(b_ca + b_fin) / (a_ca + a_fin):>6.1f}x"
                          + ("" if same else "   RESULTS DIFFER"))
    for p in pools.values():
        if p:
            p.close()


if __name__ == "__main__":
    main()
