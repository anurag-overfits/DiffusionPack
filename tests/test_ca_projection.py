"""Constraint-aware projection (Algorithm 1) and constraint-aware stabilization."""
import numpy as np
import pytest
import torch
from conftest import random_dims

from BPP_experiments.inference import pipeline as P
from BPP_experiments.inference.ca_projection import analyze_rule, ca_project, ca_project_single
from BPP_experiments.inference.projections import ProjectionsThroughEMS
from BPP_experiments.preferences.rules import RuleSpec

N, B = 16, 24

RULES = {
    "ground": [{"type": "ground", "a": 3}],
    "wall": [{"type": "wall", "a": 2, "side": "right"}],
    "corner": [{"type": "corner", "a": 5, "sx": "left", "sy": "back"}],
    "region": [{"type": "region", "a": 1, "side": "front"}],
    "height_cap": [{"type": "height_cap", "a": 4, "cap": 0.6}],
    "all_on_floor": [{"type": "ground", "a": i} for i in (0, 6, 9)],
    "k_on_floor": [{"type": "k_on_floor", "items": [1, 2, 7, 8], "k": 2}],
    "on_top": [{"type": "on_top", "a": 3, "b": 8}],
    "chain3": [{"type": "on_top", "a": 4, "b": 9}, {"type": "on_top", "a": 2, "b": 4}],
    "beside": [{"type": "beside", "a": 3, "b": 8, "dir": "left"}],
    "same_level": [{"type": "same_level", "a": 3, "b": 8}],
    "clear": [{"type": "clear", "a": 3, "b": 8, "dir": "right", "dist": 0.15}],
    "mixed": [{"type": "ground", "a": 6}, {"type": "on_top", "a": 4, "b": 6}, {"type": "wall", "a": 13, "side": "left"}],
}


def _instance(seed=0, n=N, b=B):
    dims = random_dims(n, seed).clamp(max=0.3)
    dims[[2, 3, 4]] = 0.2  # stacked cuboids are no larger than what carries them
    dims[[6, 8, 9]] = 0.3
    cents = P.uniform_centroids(dims, b, "cpu", seed)
    return cents, dims[None].repeat(b, 1, 1)


def test_rule_analysis_recovers_pins_and_dependencies():
    dims = random_dims(N, 0).numpy()
    info = analyze_rule(RuleSpec(RULES["chain3"]).build(), dims)
    assert info.pinned[4].all() and info.pinned[2].all() and not info.pinned[9].any()
    # 2 reads the *pinned* value of 4, which is itself a function of 9 only
    assert info.deps[4] == {9} and 9 in info.deps[2]
    assert set(np.nonzero(info.constrained)[0]) == {2, 4, 9}
    info = analyze_rule(RuleSpec(RULES["ground"]).build(), dims)
    assert info.pinned[3].tolist() == [False, False, True] and info.pinned.sum() == 1
    assert analyze_rule(None, dims).empty


def test_empty_rule_reduces_exactly_to_plain_projection():
    cents, dims = _instance(1)
    ref_c, ref_m = P.project(cents, dims, "EMS")
    c, m, sat, imm = ca_project(cents, dims, None)
    assert torch.equal(c, ref_c) and torch.equal(m, ref_m) and sat.all() and not imm.any()
    # a rule that pins nothing (cap that never binds) is also M = {}
    c, m, sat, imm = ca_project(cents, dims, RuleSpec([{"type": "height_cap", "a": 0, "cap": 5.0}]))
    assert torch.equal(c, ref_c) and torch.equal(m, ref_m)


def test_single_candidate_core_matches_reference_ems_without_rule():
    """The Algorithm-1 loop with P = {} is the reference EMS operator."""
    cents, dims = _instance(2, b=6)
    ref_c, ref_m = ProjectionsThroughEMS().project_cuboids_2(cents.double(), dims.double(), {})
    info = analyze_rule(None, dims[0].numpy())
    for b in range(cents.shape[0]):
        r = ca_project_single(cents[b].numpy(), dims[b].numpy(), None, info)
        assert (r.placed == ref_m[b].numpy()).all()
        assert np.allclose(r.centroids, ref_c[b].numpy(), atol=1e-6)


@pytest.mark.parametrize("name", sorted(RULES))
def test_returned_packings_satisfy_hard_preference_by_construction(name):
    spec = RuleSpec(RULES[name])
    f = spec.build()
    cents, dims = _instance(4)
    cents = f(cents, dims)  # inpainting, as in the sampler
    c, m, sat, imm = ca_project(cents, dims, spec, require_support=True)
    assert sat.any(), "no candidate could satisfy the rule"
    # (1) geometric guarantee holds for every candidate, satisfied or not
    assert P.is_feasible(c, dims, m).all()
    # (2) satisfied candidates are fixed points of f and pass the independent predicate
    fixed = torch.where(m[..., None], c, cents)
    moved = (f(f(fixed, dims), dims) - fixed).abs().amax(dim=-1)
    assert (moved[sat][imm[sat]] <= 1e-4).all()
    assert spec.check(c, dims, m)[sat].all()
    # (3) constraint-aware stabilization never moves / removes constrained cuboids
    fin = P.finalize(c, dims, m, immovable=imm)
    keep = sat & fin.stable
    assert torch.equal(fin.placed[keep][imm[keep]], m[keep][imm[keep]])
    assert torch.allclose(fin.centroids[keep][imm[keep]], c[keep][imm[keep]])
    assert spec.check(fin.centroids, dims, fin.placed)[keep].all()
    assert P.is_feasible(fin.centroids, dims, fin.placed)[keep].all()


def test_infeasible_preference_is_reported_not_relocated():
    # two cuboids pinned to the same pose cannot both be placed
    spec = RuleSpec([{"type": "pose", "a": 0, "xyz": [0.15, 0.15, 0.15]},
                     {"type": "pose", "a": 1, "xyz": [0.15, 0.15, 0.15]}])
    dims = torch.full((6, 3), 0.3)
    cents = spec.build()(torch.rand(4, 6, 3), dims[None].repeat(4, 1, 1))
    info = analyze_rule(spec.build(), dims.numpy())
    r = ca_project_single(cents[0].numpy(), dims.numpy(), spec.build(), info)
    assert not r.satisfied and r.infeasible.sum() == 1
    j = int(np.nonzero(r.infeasible)[0][0])
    assert not r.placed[j]
    other = 1 - j
    assert np.allclose(r.centroids[other], [0.15, 0.15, 0.15])


def test_plain_projection_can_break_a_hard_preference():
    """The failure mode the reviewers pointed out: P_C relocates inpainted cuboids."""
    spec = RuleSpec(RULES["chain3"])
    cents, dims = _instance(4, b=64)
    cents = spec.build()(cents, dims)
    c, m = P.project(cents, dims, "EMS")
    assert not spec.check(c, dims, m).all()


def test_unsupported_anchor_discards_candidate():
    dims = torch.tensor([[[0.2, 0.2, 0.2], [0.2, 0.2, 0.2]]])
    cents = torch.tensor([[[0.1, 0.1, 0.5], [0.5, 0.5, 0.1]]])  # item 0 floats
    placed = torch.ones(1, 2, dtype=torch.bool)
    imm = torch.tensor([[True, False]])
    fin = P.finalize(cents, dims, placed, immovable=imm)
    assert not fin.stable[0] and torch.allclose(fin.centroids[0, 0], cents[0, 0])
    assert P.finalize(cents, dims, placed).stable[0]  # plain stabilization just drops it
