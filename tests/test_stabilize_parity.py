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


# --- constraint-aware variant: immovable cuboids + discard flag ---------------------------------------
@pytest.mark.parametrize("how", ["projected", "random"])
@pytest.mark.parametrize("kind", ["grid", "rsd", "overfull"])
@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("frac", [0.1, 0.4, 1.0])
def test_stabilize_exact_with_immovable(how, kind, n, frac):
    c, d, m = _inputs(kind, n, 96, 900 + n, how)
    g = torch.Generator(device="cuda").manual_seed(n)
    imm = torch.rand((96, n), generator=g, device="cuda") < frac  # may include unplaced cuboids
    ref = _stab(c, d, m, False, immovable=imm)
    got = _stab(c, d, m, True, immovable=imm)
    _assert_same(ref, got, f"imm/{how}/{kind}/N={n}/frac={frac}")
    if frac == 1.0 and how == "random":  # unsupported immovable cuboids must trigger discard
        assert ref[3].any(), "test input should exercise the discard flag"


@pytest.mark.parametrize("rules", [
    [{"type": "ground", "a": 3}],
    [{"type": "on_top", "a": 3, "b": 8}],
    [{"type": "ground", "a": 6}, {"type": "on_top", "a": 4, "b": 6}, {"type": "wall", "a": 13, "side": "left"}],
    [{"type": "k_on_floor", "items": [1, 2, 7, 8], "k": 2}],
])
def test_stabilize_exact_on_constraint_aware_projection(rules):
    """Real masks: the immovable set returned by ca_project (pinned cuboids + their dependencies)."""
    from conftest import random_dims

    from BPP_experiments.inference.ca_projection import ca_project
    from BPP_experiments.preferences.rules import RuleSpec

    n, B = 16, 24
    dims = random_dims(n, 0).clamp(max=0.3)
    dims[[2, 3, 4]] = 0.2
    dims[[6, 8, 9]] = 0.3
    cents = P.uniform_centroids(dims, B, "cpu", 0)
    dims = dims[None].repeat(B, 1, 1)
    spec = RuleSpec(rules)
    cents = spec.build()(cents, dims)
    c, m, sat, imm = ca_project(cents.cuda(), dims.cuda(), spec, require_support=True)
    dc = dims.cuda()
    assert imm.any()
    _assert_same(_stab(c, dc, m, False, immovable=imm), _stab(c, dc, m, True, immovable=imm), "ca")
