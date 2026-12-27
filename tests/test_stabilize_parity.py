"""
The CUDA stabilization (``stabilize_cuda``) must equal the torch ``pipeline.stabilize`` exactly
(centroids, placed mask, support percentages).  Covers the batch-level stopping rule of the torch loop
(rows that are already stable still receive the extra drop passes of unstable neighbours).
"""
import os

import pytest
import torch
from parity import make_batch

from BPP_experiments.inference import pipeline as P

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def _stab(c, d, m, use_cuda, **kw):
    os.environ["BPP_STAB_CUDA"] = "1" if use_cuda else "0"
    P._CUDA_EMS_OK = None
    try:
        return P.stabilize(c, d, m, **kw)
    finally:
        os.environ["BPP_STAB_CUDA"] = "1"


def _assert_same(ref, got, tag):
    for name, a, b in zip(("centroids", "placed", "support", "discard"), ref, got):
        assert torch.equal(a, b), f"{tag}: {name} differ ({(a != b).sum().item()} elements)"


def _inputs(kind, n, rows, seed, how):
    cents, dims = make_batch(kind, n, rows, seed)
    cents, dims = cents.cuda(), dims.cuda()
    if how == "projected":  # realistic: output of the projection
        cents, placed = P.project(cents, dims, "EMS")
    elif how == "random":  # floating / overlapping boxes, random placed masks
        g = torch.Generator(device="cuda").manual_seed(seed)
        placed = torch.rand((rows, n), generator=g, device="cuda") > 0.2
    else:  # everything "placed", includes unplaced -1 positions of overfull rows
        placed = torch.ones((rows, n), dtype=torch.bool, device="cuda")
    return cents, dims, placed


@pytest.mark.parametrize("how", ["projected", "random", "all"])
@pytest.mark.parametrize("kind", ["grid", "rsd", "continuous", "overfull"])
@pytest.mark.parametrize("n", [5, 16, 32])
def test_stabilize_exact(how, kind, n):
    c, d, m = _inputs(kind, n, 128, 300 + n, how)
    _assert_same(_stab(c, d, m, False), _stab(c, d, m, True), f"{how}/{kind}/N={n}")


@pytest.mark.parametrize("xy_tol", [1e-3, 0.05])
def test_stabilize_exact_other_tolerances(xy_tol):
    c, d, m = _inputs("grid", 16, 128, 11, "projected")
    kw = dict(xy_overlap_tolerance=xy_tol)
    _assert_same(_stab(c, d, m, False, **kw), _stab(c, d, m, True, **kw), f"xy_tol={xy_tol}")


def test_batch_coupling_is_reproduced():
    """Row results depend on which other rows are in the batch (shared stop round); the kernel must too."""
    c, d, m = _inputs("rsd", 16, 96, 5, "projected")
    for lo, hi in [(0, 96), (0, 8), (40, 56)]:
        _assert_same(_stab(c[lo:hi], d[lo:hi], m[lo:hi], False), _stab(c[lo:hi], d[lo:hi], m[lo:hi], True), f"rows {lo}:{hi}")
