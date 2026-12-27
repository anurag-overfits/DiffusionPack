"""
Hybrid constraint-aware projection (constrained phase on the CPU, free phase in one GPU launch) must equal the
pure-CPU ``ca_project`` exactly: centroids, placed mask, satisfied flag and immovable mask (``torch.equal``).
"""
import numpy as np
import pytest
import torch
from conftest import random_dims
from test_ca_projection import RULES

from BPP_experiments.inference import pipeline as P
from BPP_experiments.inference.ca_projection import ca_project
from BPP_experiments.preferences.rules import RuleSpec

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def _instance(seed, n, b):
    dims = random_dims(n, seed).clamp(max=0.3)
    dims[[2, 3, 4]] = 0.2
    dims[[6, 8, 9]] = 0.3
    cents = P.uniform_centroids(dims, b, "cpu", seed)
    return cents, dims[None].repeat(b, 1, 1)


def _both(spec, cents, dims, **kw):
    cpu = ca_project(cents, dims, spec, **kw)
    gpu = ca_project(cents.cuda(), dims.cuda(), spec, **kw)
    return cpu, gpu


def _assert_equal(cpu, gpu, tag):
    for name, a, b in zip(("centroids", "placed", "satisfied", "immovable"), cpu, gpu):
        assert torch.equal(a, b.cpu()), f"{tag}: {name} differ"


@pytest.mark.parametrize("name", sorted(RULES))
@pytest.mark.parametrize("n", [16, 32])
@pytest.mark.parametrize("require_support", [False, True])
def test_hybrid_equals_cpu(name, n, require_support):
    spec = RuleSpec(RULES[name])
    cents, dims = _instance(3, n, 24)
    cents = spec.build()(cents, dims)  # inpainting, as in the sampler
    cpu, gpu = _both(spec, cents, dims, require_support=require_support)
    _assert_equal(cpu, gpu, f"{name}/N={n}/support={require_support}")


@pytest.mark.parametrize("seed", range(6))
def test_hybrid_equals_cpu_many_instances(seed):
    spec = RuleSpec(RULES["mixed"])
    cents, dims = _instance(seed, 16, 32)
    cents = spec.build()(cents, dims)
    _assert_equal(*_both(spec, cents, dims, require_support=True), f"seed={seed}")


def test_hybrid_without_inpainting_and_infeasible_rule():
    # raw (non-inpainted) candidates, and a rule that cannot be satisfied (two cuboids pinned to one pose)
    cents, dims = _instance(1, 16, 16)
    spec = RuleSpec([{"type": "pose", "a": 0, "xyz": [0.15, 0.15, 0.15]},
                     {"type": "pose", "a": 1, "xyz": [0.15, 0.15, 0.15]}])
    _assert_equal(*_both(spec, cents, dims), "infeasible")
    _assert_equal(*_both(RuleSpec(RULES["on_top"]), cents, dims), "raw on_top")


def test_hybrid_empty_rule_is_plain_projection():
    cents, dims = _instance(2, 16, 16)
    cpu, gpu = _both(None, cents, dims)
    _assert_equal(cpu, gpu, "empty rule")
