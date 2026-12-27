"""The step trace (used for visualisation and as a readable oracle) must equal the reference."""
import numpy as np
import pytest
import torch
from parity import KINDS, make_batch, run_reference

from BPP_experiments.inference.ems_trace import trace_ems_projection


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [8, 16, 32])
def test_trace_matches_reference_exactly(kind, n):
    cents, dims = make_batch(kind, n, rows=40, seed=n)
    rc, rm = run_reference(cents, dims)
    for r in range(cents.shape[0]):
        tr = trace_ems_projection(cents[r].numpy(), dims[r].numpy())
        assert np.array_equal(tr.centroids_out, rc[r].numpy()), (kind, n, r)
        assert np.array_equal(tr.placed, rm[r].numpy()), (kind, n, r)


def test_trace_steps_are_consistent():
    cents, dims = make_batch("grid", 16, rows=1, seed=5)
    tr = trace_ems_projection(cents[0].numpy(), dims[0].numpy())
    assert len(tr.steps) == int(tr.placed.sum())
    assert sorted(s.item for s in tr.steps) == sorted(np.nonzero(tr.placed)[0].tolist())
    for s in tr.steps:
        # the placed box lies inside the free space it was cut from, and is inside the container
        assert (s.box_min >= s.chosen_ems[1] - 1e-5).all() and (s.box_max <= s.chosen_ems[2] + 1e-5).all()
        assert (s.box_min >= -1e-5).all() and (s.box_max <= 1.001).all()
        np.testing.assert_allclose(s.distance, np.linalg.norm(s.centroid - s.predicted), rtol=1e-4, atol=1e-6)


def test_overfull_instance_reports_why_it_stopped():
    cents, dims = make_batch("overfull", 24, rows=1, seed=1)
    tr = trace_ems_projection(cents[0].numpy(), dims[0].numpy())
    assert not tr.placed.all()
    assert (tr.centroids_out[~tr.placed] == -1).all()
    assert tr.stop_reason != "all placed"
