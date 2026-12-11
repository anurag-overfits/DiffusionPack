"""Rule library and suite generator."""
import collections

import pytest
import torch

from BPP_experiments.inference.pipeline import SamplerConfig, cost_gradient, lambda_grid
from BPP_experiments.preferences.rules import RuleSpec
from BPP_experiments.preferences.suite import COMPOSITION, build_suite


def _spec_inputs(inst, b=8, seed=0):
    dims = torch.tensor(inst["dims"], dtype=torch.float32)[None].repeat(b, 1, 1)
    g = torch.Generator().manual_seed(seed)
    return torch.rand(dims.shape, generator=g), dims


@pytest.mark.data
@pytest.mark.parametrize("n_objects", [5, 16, 32])
def test_suite_composition_matches_table6(bench_dir, n_objects):
    suite = build_suite(bench_dir, n_objects)
    assert len(suite) == 400
    cats = collections.Counter(i["category"] for i in suite)
    assert cats == {"Placement": 150, "Grouping": 50, "Ordering": 50, "Proximity": 50,
                    "Separation": 50, "Mixed": 50}
    assert {i["family"] for i in suite} == {f for _, f, _ in COMPOSITION} and len(COMPOSITION) == 16
    lo = {5: 5, 16: 16, 32: 28}[n_objects]  # the 32-item CSD files hold < 400 full instances
    assert all(lo <= len(i["dims"]) <= n_objects for i in suite)
    assert build_suite(bench_dir, n_objects)[17]["command"] == suite[17]["command"]  # deterministic


@pytest.mark.data
@pytest.mark.parametrize("n_objects", [5, 16])
def test_inpainting_makes_predicate_true_and_cost_zero(bench_dir, n_objects):
    """f, cost and check of every suite instance agree with each other."""
    for inst in build_suite(bench_dir, n_objects, scale=0.2):
        spec = RuleSpec(inst["rules"])
        c, d = _spec_inputs(inst)
        placed = torch.ones(c.shape[:2], dtype=torch.bool)
        f, cost = spec.build(), spec.cost()
        out = f(f(c, d), d)
        assert torch.allclose(f(out, d), out, atol=1e-6), inst["family"]  # fixed point
        assert cost(out, d).abs().max() < 1e-8, inst["family"]
        if inst["family"] not in ("exact_pose",):  # geometric predicate, incl. relations
            assert spec.check(out, d, placed).all(), inst["command"]
        placed[:, inst["items"][0]] = False  # an unplaced constrained cuboid never passes
        if not inst["family"].startswith("k_on_floor"):
            assert not spec.check(out, d, placed).any()


@pytest.mark.data
def test_cost_gradient_descends_towards_satisfaction(bench_dir):
    for inst in build_suite(bench_dir, 16, scale=0.1):
        spec = RuleSpec(inst["rules"])
        c, d = _spec_inputs(inst, seed=1)
        cost = spec.cost()
        before = cost(c, d)
        g = cost_gradient(cost, c, d)
        assert torch.isfinite(g).all()
        after = cost(c - 0.05 * g, d)
        assert (after <= before + 1e-7).all(), inst["family"]


def test_lambda_grid_is_16_groups_of_32():
    lam = lambda_grid(SamplerConfig(), "cpu").flatten()
    assert lam.shape == (512,) and lam.unique().numel() == 16
    assert lam.min() == 1 and lam.max() == 25 and (lam.view(16, 32).std(dim=1) == 0).all()
