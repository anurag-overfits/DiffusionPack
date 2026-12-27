"""
Stage-by-stage timing of the post-diffusion part of the pipeline (projection -> finalize -> select).

The diffusion sampler is NOT timed here (no trained weights needed); uniform random centroids stand
in for its output.  Use the paper's ~5 s (512 candidates) as the denoising cost for context.

  python scripts/profile_pipeline.py --candidates 16 32 --n 16 32 --device cuda
"""
import argparse
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from parity import make_batch  # noqa: E402

from BPP_experiments.inference import pipeline as P  # noqa: E402


def timed(fn, device, repeat):
    for _ in range(2):
        fn()
    ts = []
    for _ in range(repeat):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts), out


def profile_immovable(a):
    print(f"device={a.device}  constraint-aware finalize (immovable mask, ~20% of cuboids), ms, median of {a.repeat}")
    print(f"{'N':>3} {'B':>4} | {'finalize torch':>14} {'finalize kernel':>15} | {'speedup':>7}")
    print("-" * 54)
    for n in a.n:
        for B in a.candidates:
            _, d1 = make_batch("rsd", n, 1, seed=n)
            dims = d1.expand(B, -1, -1).contiguous().to(a.device)
            cents = torch.rand((B, n, 3), generator=torch.Generator().manual_seed(1)).to(a.device)
            c, m = P.project(cents, dims, "EMS")
            imm = (torch.rand((B, n), generator=torch.Generator().manual_seed(2)) < 0.2).to(a.device) & m
            os.environ["BPP_STAB_CUDA"] = "0"
            t_t, ft = timed(lambda: P.finalize(c, dims, m, immovable=imm), a.device, a.repeat)
            os.environ["BPP_STAB_CUDA"] = "1"
            P._CUDA_EMS_OK = None
            t_k, fk = timed(lambda: P.finalize(c, dims, m, immovable=imm), a.device, a.repeat)
            assert torch.equal(ft.centroids, fk.centroids) and torch.equal(ft.placed, fk.placed)
            print(f"{n:>3} {B:>4} | {t_t:>14.1f} {t_k:>15.1f} | {t_t / t_k:>6.0f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, nargs="+", default=[16, 32, 512])
    ap.add_argument("--n", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--immovable", action="store_true",
                    help="time the constraint-aware finalize (random immovable mask) with torch vs the CUDA kernel")
    a = ap.parse_args()
    if a.immovable:
        return profile_immovable(a)

    print(f"device={a.device}  (ms, median of {a.repeat})")
    print(f"{'N':>3} {'B':>4} | {'proj vec':>9} {'proj cuda':>9} | {'finalize':>9} {'select':>7} | "
          f"{'post-diff total (cuda)':>22} {'(vec)':>8}")
    print("-" * 92)
    for n in a.n:
        for B in a.candidates:
            c1, d1 = make_batch("rsd", n, 1, seed=n)
            dims = d1.expand(B, -1, -1).contiguous().to(a.device)  # one instance, B candidates
            cents = torch.rand((B, n, 3), generator=torch.Generator().manual_seed(1)).to(a.device)

            os.environ["BPP_EMS_CUDA"] = "0"
            t_vec, (cv, mv) = timed(lambda: P.project(cents, dims, "EMS"), a.device, a.repeat)
            os.environ["BPP_EMS_CUDA"] = "1"
            P._CUDA_EMS_OK = None
            t_cu, (cc, mc) = timed(lambda: P.project(cents, dims, "EMS"), a.device, a.repeat) \
                if a.device == "cuda" else (float("nan"), (cv, mv))
            # the repo's vectorized op very rarely differs from the reference; the kernel does not
            diff = int(((cv != cc).any(-1).any(-1) | (mv != mc).any(1)).sum())
            if diff:
                print(f"      note: vectorized differs from kernel in {diff}/{B} rows")

            t_fin, fin = timed(lambda: P.finalize(cc, dims, mc), a.device, a.repeat)
            t_sel, _ = timed(lambda: P.select_best(fin), a.device, a.repeat)
            print(f"{n:>3} {B:>4} | {t_vec:>9.1f} {t_cu:>9.1f} | {t_fin:>9.1f} {t_sel:>7.1f} | "
                  f"{t_cu + t_fin + t_sel:>22.1f} {t_vec + t_fin + t_sel:>8.1f}")


if __name__ == "__main__":
    main()
