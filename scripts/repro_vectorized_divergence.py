"""
Repro for the TODO in OPTIMIZED.md: ``ProjectionsThroughEMSVectorized`` (what ``pipeline.project`` used before the
CUDA kernel) does not always equal the reference ``ProjectionsThroughEMS``; the CUDA kernel does.

  python scripts/repro_vectorized_divergence.py          # needs a CUDA device
Before the fix (EMS dedup on): N=16 -> 1/512 rows differ, N=32 -> 3/512 rows differ (T4, torch 2.5.1; also on CPU).
After the fix (dedup off by default): 0/512 at both sizes. See OPTIMIZED.md.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from parity import make_batch, run_reference  # noqa: E402

from BPP_experiments.inference.projections import (  # noqa: E402
    ProjectionsThroughEMSCuda,
    ProjectionsThroughEMSVectorized,
)


def bad_rows(a, b):
    return int(((a[0] != b[0]).any(-1).any(-1) | (a[1] != b[1]).any(1)).sum())


for n in (16, 32):
    B = 512
    _, d1 = make_batch("rsd", n, 1, seed=n)  # one instance, B candidates (same call as scripts/profile_pipeline.py)
    dims = d1.expand(B, -1, -1).contiguous()
    cents = torch.rand((B, n, 3), generator=torch.Generator().manual_seed(1))
    ref = run_reference(cents, dims)
    kern = [x.cpu() for x in ProjectionsThroughEMSCuda().project_cuboids_2(cents.cuda(), dims.cuda(), {})]
    vec = [x.cpu() for x in ProjectionsThroughEMSVectorized(max_ems=None).project_cuboids_2(cents.cuda(), dims.cuda(), {})]
    print(f"N={n}: kernel vs reference {bad_rows(kern, ref)}/{B} rows, vectorized vs reference {bad_rows(vec, ref)}/{B} rows")
