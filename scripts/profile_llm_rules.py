"""
Where does the constraint-aware path spend its time when the hard preference is a *generated program*?

Without --codes-dir it uses HAND-WRITTEN stand-ins (vectorized torch, `index_dict` lookups, clamps, no Python `if` on
tensors; minimal to loop-heavy). With --codes-dir it loads one .py file per program defining
`project_centroids(centroids, dimensions, index_dict)`. scripts/claude_rules/ holds programs that Claude wrote from the
repo's PROJECT_PROMPT for natural-language commands (not GPT-4o output: no API key was available).

Reports, per program: rule-analysis cost, rule calls per candidate, how much of the constrained phase (the part that
stays on the CPU) is spent inside the rule, and the end-to-end CA-P_C time before (CPU only) / after (hybrid).

  python scripts/profile_llm_rules.py --n 16 32 --candidates 16
"""
import argparse
import dataclasses
import glob
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from conftest import random_dims  # noqa: E402

from BPP_experiments.inference import ca_projection as CA  # noqa: E402
from BPP_experiments.inference import pipeline as P  # noqa: E402
from BPP_experiments.preferences.llm import LLMRuleSpec  # noqa: E402

PROGRAMS = {
    "ground": '''
def project_centroids(centroids, dimensions, index_dict):
    idx = index_dict["blue"]
    new_centroids = centroids.clone()
    new_centroids[:, idx, 2] = dimensions[:, idx, 2] / 2
    return new_centroids
''',
    "wall": '''
def project_centroids(centroids, dimensions, index_dict):
    idx = index_dict["green"]
    new_centroids = centroids.clone()
    new_centroids[:, idx, 0] = 1.0 - dimensions[:, idx, 0] / 2
    return new_centroids
''',
    "on_top": '''
def project_centroids(centroids, dimensions, index_dict):
    a = index_dict["yellow"]
    b = index_dict["olive"]
    new_centroids = centroids.clone()
    top_b = centroids[:, b, 2] + dimensions[:, b, 2] / 2
    new_centroids[:, a, 2] = top_b + dimensions[:, a, 2] / 2
    half_a = dimensions[:, a, :2] / 2
    xy = torch.minimum(torch.maximum(centroids[:, b, :2], half_a), 1.0 - half_a)
    new_centroids[:, a, :2] = xy
    return new_centroids
''',
    "mixed": '''
def project_centroids(centroids, dimensions, index_dict):
    base = index_dict["orange"]
    top = index_dict["magenta"]
    wall = list(index_dict.values())[13]
    new_centroids = centroids.clone()
    new_centroids[:, base, 2] = dimensions[:, base, 2] / 2
    top_base = new_centroids[:, base, 2] + dimensions[:, base, 2] / 2
    new_centroids[:, top, 2] = top_base + dimensions[:, top, 2] / 2
    half_t = dimensions[:, top, :2] / 2
    new_centroids[:, top, :2] = torch.minimum(torch.maximum(centroids[:, base, :2], half_t), 1.0 - half_t)
    new_centroids[:, wall, 0] = dimensions[:, wall, 0] / 2
    return new_centroids
''',
    "k_on_floor": '''
def project_centroids(centroids, dimensions, index_dict):
    names = ["green", "blue", "cyan", "olive"]
    idxs = torch.tensor([index_dict[n] for n in names], device=centroids.device)
    bottoms = centroids[:, idxs, 2] - dimensions[:, idxs, 2] / 2
    order = torch.argsort(bottoms, dim=1)[:, :2]
    chosen = idxs[order]
    bs = torch.arange(centroids.shape[0], device=centroids.device)[:, None]
    new_centroids = centroids.clone()
    new_centroids[bs, chosen, 2] = dimensions[bs, chosen, 2] / 2
    return new_centroids
''',
    "clear (verbose)": '''
def project_centroids(centroids, dimensions, index_dict):
    a = index_dict["cyan"]
    b = index_dict["olive"]
    D = 0.15
    new_centroids = centroids.clone()
    x_a = centroids[:, a, 0]
    half_a = dimensions[:, a, 0] / 2
    right_edge_b = centroids[:, b, 0] + dimensions[:, b, 0] / 2
    left_edge_a = x_a - half_a
    required_left = right_edge_b + D
    shift = F.relu(required_left - left_edge_a)
    new_x = x_a + shift
    new_x = torch.minimum(new_x, 1.0 - half_a)
    new_centroids[:, a, 0] = new_x
    return new_centroids
''',
    "loop over all cuboids": '''
def project_centroids(centroids, dimensions, index_dict):
    target = index_dict["red"]
    anchor = index_dict["blue"]
    new_centroids = centroids.clone()
    for i in range(centroids.shape[1]):
        if i == target:
            new_centroids[:, i, 2] = centroids[:, anchor, 2] + dimensions[:, anchor, 2] / 2 + dimensions[:, i, 2] / 2
            new_centroids[:, i, 0] = centroids[:, anchor, 0]
            new_centroids[:, i, 1] = centroids[:, anchor, 1]
    return new_centroids
''',
    "pairwise loop (worst-case style)": '''
def project_centroids(centroids, dimensions, index_dict):
    target = index_dict["red"]
    new_centroids = centroids.clone()
    lowest = torch.zeros_like(centroids[:, 0, 2])
    for j in range(centroids.shape[1]):
        if j == target:
            continue
        overlap_x = torch.clamp(torch.minimum(centroids[:, target, 0] + dimensions[:, target, 0] / 2,
                                              centroids[:, j, 0] + dimensions[:, j, 0] / 2)
                                - torch.maximum(centroids[:, target, 0] - dimensions[:, target, 0] / 2,
                                                centroids[:, j, 0] - dimensions[:, j, 0] / 2), min=0)
        lowest = lowest + overlap_x * 0.0
    new_centroids[:, target, 2] = dimensions[:, target, 2] / 2 + lowest
    return new_centroids
''',
}


def load_programs(codes_dir):
    if not codes_dir:
        return PROGRAMS
    return {os.path.basename(p): open(p).read() for p in sorted(glob.glob(os.path.join(codes_dir, "*.py")))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--candidates", type=int, default=16)
    ap.add_argument("--codes-dir", default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    use_cuda = torch.cuda.is_available()
    print(("(programs from %s" % a.codes_dir if a.codes_dir else "(hand-written stand-ins") + "; times in ms; 1 CPU worker)")
    print(f"{'program':32s} {'N':>3} {'cons':>4} {'->free':>6} | {'analyze':>7} {'f calls':>7} {'f ms/call':>9} | "
          f"{'phase1/cand':>11} {'in rule':>7} | {'full CPU/cand':>13} | {'hybrid B total':>14} {'CPU-only B total':>16} {'speedup':>7} | "
          f"{'idem':>4} {'batch':>5} {'calls B':>7} {'phase1 B':>8} {'no-batch B':>10} {'batch gain':>10}")
    print("-" * 220)
    for name, code in load_programs(a.codes_dir).items():
        for n in a.n:
            dims = random_dims(n, 0).clamp(max=0.3)
            dims[[2, 3, 4]] = 0.2
            dims[[6, 8, 9]] = 0.3
            B = a.candidates
            cents = P.uniform_centroids(dims, B, "cpu", 0)
            d = dims[None].repeat(B, 1, 1)
            D = dims.numpy().astype(np.float64)
            spec = LLMRuleSpec(code)
            f = spec.build()
            cents = f(cents, d)  # inpainting, as in the sampler
            t0 = time.perf_counter()
            info = CA.analyze_rule(f, D)
            t_an = (time.perf_counter() - t0) * 1e3
            if info.empty:
                print(f"{name:32s} {n:>3}  (rule pins nothing at this N -> plain P_C)")
                continue
            calls, tf = [0], [0.0]

            def fw(c, dd, f=f):
                t = time.perf_counter()
                o = f(c, dd)
                tf[0] += time.perf_counter() - t
                calls[0] += 1
                return o

            C = cents.numpy().astype(np.float64)
            info0 = dataclasses.replace(info, idempotent=False, batchable=False)  # the original path, for the baseline columns
            t0 = time.perf_counter()
            phase1 = [CA.ca_project_single(C[b], D, fw, info0, require_support=True, stop_before_free=True)
                      for b in range(B)]
            reach = sum(r.pending for r in phase1) / B * 100  # candidates that get past the constrained phase
            t1 = (time.perf_counter() - t0) / B * 1e3
            share = tf[0] / ((time.perf_counter() - t0)) * 100
            per_call = tf[0] / max(calls[0], 1) * 1e3
            t0 = time.perf_counter()
            for b in range(min(B, 8)):
                CA.ca_project_single(C[b], D, f, info0, require_support=True)
            t_full = (time.perf_counter() - t0) / min(B, 8) * 1e3
            # batched constrained phase: ONE rule call per lockstep round for all B candidates
            bcalls = [0]

            def fb(c, dd, f=f):
                bcalls[0] += 1
                return f(c, dd)

            t0 = time.perf_counter()
            CA.ca_project_many(C, D, fb, info, require_support=True, stop_before_free=True)
            t_p1_batched = (time.perf_counter() - t0) * 1e3

            def timed(batch):
                os.environ["BPP_CA_BATCH"] = "1" if batch else "0"
                os.environ["BPP_CA_IDEMPOTENT"] = "1" if batch else "0"
                CA.ca_project(cc, dc, spec, require_support=True)
                ts = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    CA.ca_project(cc, dc, spec, require_support=True)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1e3)
                os.environ.pop("BPP_CA_BATCH"), os.environ.pop("BPP_CA_IDEMPOTENT")
                return statistics.median(ts)

            if use_cuda:
                dc, cc = d.cuda(), cents.cuda()
                os.environ["BPP_CA_CUDA"] = "1"
                t_hyb = timed(True)  # batched rule calls + idempotent skip (the default)
                t_nob = timed(False)  # the previous behaviour: one candidate at a time, f applied twice
            else:
                t_hyb = t_nob = float("nan")
            print(f"{name:32s} {n:>3} {int(info.constrained.sum()):>4} {reach:>5.0f}% | {t_an:>7.1f} {calls[0] / B:>7.1f} {per_call:>9.3f} | "
                  f"{t1:>11.2f} {share:>6.0f}% | {t_full:>13.2f} | {t_hyb:>14.1f} {t_full * B:>16.1f} {t_full * B / t_hyb:>6.1f}x | "
                  f"{str(info.idempotent)[0]:>4} {str(info.batchable)[0]:>5} {bcalls[0]:>7} {t_p1_batched:>8.1f} {t_nob:>10.1f} {t_nob / t_hyb:>9.1f}x")


if __name__ == "__main__":
    main()
