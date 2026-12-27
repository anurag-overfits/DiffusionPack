"""Projection operators: feasibility guarantees and vectorized/reference parity."""
import pytest
import torch
from conftest import random_dims

from BPP_experiments.inference import pipeline as P
from BPP_experiments.inference.projections import ProjectionsThroughEMS, ProjectionsThroughEMSVectorized


def _layout(n, b, seed):
    dims = random_dims(n, seed)[None].repeat(b, 1, 1)
    cents = P.uniform_centroids(dims[0], b, "cpu", seed)
    return cents, dims


@pytest.mark.parametrize("method", ["EMS", "EP", "CP"])
@pytest.mark.parametrize("n", [5, 16, 32])
def test_projection_is_feasible(method, n):
    """Every placed cuboid is inside the container and overlap-free (the 'guarantee')."""
    cents, dims = _layout(n, 24, seed=n)
    out, placed = P.project(cents, dims, method)
    assert placed.any(dim=1).all()
    assert P.is_feasible(out, dims, placed).all()


def test_ems_vectorized_matches_reference():
    cents, dims = _layout(16, 12, seed=3)
    ref_c, ref_m = ProjectionsThroughEMS().project_cuboids_2(cents.clone(), dims.clone(), {})
    vec_c, vec_m = ProjectionsThroughEMSVectorized().project_cuboids_2(cents.clone(), dims.clone(), {})
    assert torch.equal(ref_m, vec_m)
    assert torch.allclose(ref_c, vec_c, atol=1e-6)


def test_stabilization_gives_supported_feasible_packings():
    cents, dims = _layout(32, 32, seed=7)
    out, placed = P.project(cents, dims, "EMS")
    fin = P.finalize(out, dims, placed)
    assert fin.stable.any()
    sup = P._METRICS.calculate_support_area_metric(fin.centroids, dims, fin.placed)[1]
    ok = fin.stable
    assert ((sup[ok] >= P.SUPPORT_THRESHOLD) | ~fin.placed[ok]).all()
    assert P.is_feasible(fin.centroids, dims, fin.placed)[ok].all()
    assert (fin.placed.sum(1) <= placed.sum(1)).all()  # stabilization never adds items


def test_diffusion_only_cleanup_is_feasible():
    cents, dims = _layout(16, 32, seed=9)
    out, placed = P.project(cents, dims, "None")
    assert P.is_feasible(out, dims, placed).all()
    fin = P.finalize(out, dims, placed, xy_overlap_tolerance=1e-3)
    assert P.is_feasible(fin.centroids, dims, fin.placed)[fin.stable].all()


def test_metrics_on_known_packing():
    # two 0.5x1x0.5 slabs side by side on the floor: UR = 1, PD = 0.5
    c = torch.tensor([[[0.25, 0.5, 0.25], [0.75, 0.5, 0.25], [0.5, 0.5, 0.9]]])
    d = torch.tensor([[[0.5, 1.0, 0.5], [0.5, 1.0, 0.5], [0.2, 0.2, 0.2]]])
    placed = torch.tensor([[True, True, False]])
    fin = P.finalize(c, d, placed)
    best = P.select_best(fin)
    assert best["ur"] == pytest.approx(1.0) and best["pd"] == pytest.approx(0.5) and best["acp"] == 2


def test_selection_is_per_metric_and_respects_eligibility():
    fin = P.Finalized(
        centroids=torch.zeros(3, 1, 3), placed=torch.ones(3, 1, dtype=torch.bool),
        stable=torch.tensor([True, True, False]),
        ur=torch.tensor([0.9, 0.5, 1.0]), pd=torch.tensor([0.2, 0.6, 0.9]), count=torch.tensor([3, 5, 9]),
    )
    best = P.select_best(fin)
    assert (best["ur"], best["pd"], best["acp"]) == (pytest.approx(0.9), pytest.approx(0.6), 5)
    assert P.select_best(fin, eligible=torch.tensor([False, False, True]))["n_eligible"] == 0


# Rows of the scripts/repro_vectorized_divergence.py batch (RSD instance, 512 candidates) on which the vectorized op
# used to differ from the reference because of its EMS dedup: N=16 row 146; N=32 rows 176, 271, 482.
_DEDUP_ROWS = [(16, [146]), (32, [176, 271, 482])]


def _repro_rows(n, rows):
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from parity import make_batch

    _, d1 = make_batch("rsd", n, 1, seed=n)
    dims = d1.expand(512, -1, -1).contiguous()
    cents = torch.rand((512, n, 3), generator=torch.Generator().manual_seed(1))
    return cents[rows].contiguous(), dims[rows].contiguous()


@pytest.mark.parametrize("n,rows", _DEDUP_ROWS)
def test_ems_vectorized_equals_reference_exactly(n, rows):
    cents, dims = _repro_rows(n, rows)
    ref_c, ref_m = ProjectionsThroughEMS().project_cuboids_2(cents.clone(), dims.clone(), {})
    vec_c, vec_m = ProjectionsThroughEMSVectorized().project_cuboids_2(cents.clone(), dims.clone(), {})
    assert torch.equal(ref_m, vec_m)
    assert torch.equal(ref_c, vec_c)


@pytest.mark.parametrize("n,rows", _DEDUP_ROWS)
def test_ems_dedup_is_not_exact(n, rows):
    """Documents why dedup is off by default: merging EMS changes results on exactly these rows."""
    cents, dims = _repro_rows(n, rows)
    ref_c, ref_m = ProjectionsThroughEMS().project_cuboids_2(cents.clone(), dims.clone(), {})
    vec_c, vec_m = ProjectionsThroughEMSVectorized(dedup=True).project_cuboids_2(cents.clone(), dims.clone(), {})
    assert not (torch.equal(ref_m, vec_m) and torch.equal(ref_c, vec_c))
