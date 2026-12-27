"""
Exact-parity tests: every faster EMS implementation must equal ``ProjectionsThroughEMS``.

The CUDA test is skipped without a GPU / built extension; when the kernel lands it only needs to be
registered in ``IMPLS`` below.
"""
import pytest
import torch
from parity import KINDS, assert_exact, make_batch, run_reference

from BPP_experiments.inference.projections import ProjectionsThroughEMSVectorized


def _vectorized(c, d):
    return ProjectionsThroughEMSVectorized().project_cuboids_2(c.clone(), d.clone(), {})


def _cuda(c, d):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    try:  # filled in when the kernel exists (planned: ProjectionsThroughEMSCuda)
        from BPP_experiments.inference.projections import ProjectionsThroughEMSCuda
    except ImportError:
        pytest.skip("ProjectionsThroughEMSCuda not implemented yet")
    return ProjectionsThroughEMSCuda().project_cuboids_2(c.cuda(), d.cuda(), {})


IMPLS = {"vectorized": _vectorized, "cuda": _cuda}


@pytest.mark.parametrize("impl", list(IMPLS))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [5, 16, 32])
def test_exact_parity(impl, kind, n):
    cents, dims = make_batch(kind, n, rows=64, seed=100 + n)
    ref = run_reference(cents, dims)
    assert_exact(ref, IMPLS[impl](cents, dims), tag=f"{impl}/{kind}/N={n}")


@pytest.mark.parametrize("impl", list(IMPLS))
def test_independent_rows_with_different_dims(impl):
    """Rows are independent instances (different dims per row), as the multi-instance kernel needs."""
    cents, dims = make_batch("grid", 16, rows=48, seed=7)
    ref = run_reference(cents, dims)
    assert_exact(ref, IMPLS[impl](cents, dims), tag=f"{impl}/mixed-rows")
    # permuting rows must permute results identically (no cross-row coupling)
    perm = torch.randperm(cents.shape[0], generator=torch.Generator().manual_seed(0))
    got = IMPLS[impl](cents[perm], dims[perm])
    assert torch.equal(got[0].cpu(), ref[0][perm]) and torch.equal(got[1].cpu(), ref[1][perm])
