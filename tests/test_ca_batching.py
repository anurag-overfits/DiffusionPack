"""
Batching the rule calls of several candidates into one call, and skipping the second application of an idempotent
rule, must not change the constrained phase: every field of every CAResult equals the original one-candidate-at-a-time
path with both optimisations off (exact equality).
"""
import dataclasses
import glob
import os

import numpy as np
import pytest
import torch
from conftest import random_dims
from test_ca_projection import RULES

from BPP_experiments.inference import ca_projection as CA
from BPP_experiments.inference import pipeline as P
from BPP_experiments.preferences.llm import LLMRuleSpec
from BPP_experiments.preferences.rules import RuleSpec

CLAUDE_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts", "claude_rules")


def _programs():
    out = {f"rules:{k}": (lambda k=k: RuleSpec(RULES[k])) for k in RULES}
    for p in sorted(glob.glob(os.path.join(CLAUDE_DIR, "*.py"))):
        out[f"claude:{os.path.basename(p)}"] = lambda p=p: LLMRuleSpec(open(p).read())
    return out


PROGRAMS = _programs()


def _instance(seed, n, b):
    dims = random_dims(n, seed).clamp(max=0.3)
    dims[[2, 3, 4]] = 0.2
    dims[[6, 8, 9]] = 0.3
    cents = P.uniform_centroids(dims, b, "cpu", seed)
    return cents, dims


def _same(a, b, tag):
    for fld in dataclasses.fields(a):
        x, y = getattr(a, fld.name), getattr(b, fld.name)
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y), f"{tag}: {fld.name} differ"
        else:
            assert x == y, f"{tag}: {fld.name} differ"


@pytest.mark.parametrize("name", sorted(PROGRAMS))
@pytest.mark.parametrize("n", [16, 32])
@pytest.mark.parametrize("stop_before_free", [False, True])
def test_batched_and_idempotent_equal_original(name, n, stop_before_free):
    spec = PROGRAMS[name]()
    f = spec.build()
    cents, dims = _instance(2, n, 12)
    d = dims[None].repeat(12, 1, 1)
    cents = f(cents, d)
    C, D = cents.numpy().astype(np.float64), dims.numpy().astype(np.float64)
    info = CA.analyze_rule(f, D)
    if info.empty:
        pytest.skip("rule pins nothing")
    plain = dataclasses.replace(info, idempotent=False, batchable=False)  # the original behaviour
    want = [CA.ca_project_single(c, D, f, plain, True, stop_before_free=stop_before_free) for c in C]
    got = CA.ca_project_many(C, D, f, info, True, stop_before_free=stop_before_free)
    for i, (a, b) in enumerate(zip(want, got)):
        _same(a, b, f"{name}/N={n}/cand {i}")


def test_probes_classify_rules():
    D = random_dims(16, 0).clamp(max=0.3).numpy().astype(np.float64)
    ground = LLMRuleSpec(open(os.path.join(CLAUDE_DIR, "01_ground.py")).read()).build()
    info = CA.analyze_rule(ground, D)
    assert info.idempotent and info.batchable

    # chained in the wrong order: needs two applications to reach its fixed point -> not idempotent
    def chained(c, d, idx=None):
        c = c.clone()
        c[:, 1, 2] = c[:, 0, 2] + 0.1  # reads 0 ...
        c[:, 0, 2] = 0.05  # ... which is pinned afterwards
        return c

    assert not CA.analyze_rule(chained, D).idempotent

    # couples batch rows (mean over the batch) -> must not be batched across candidates
    def coupled(c, d):
        c = c.clone()
        c[:, 0, 2] = c[:, 0, 2].mean() * 0 + d[:, 0, 2] / 2 + c[:, :, 2].mean() * 1e-3
        return c

    assert not CA.analyze_rule(coupled, D).batchable


def test_non_batchable_rule_falls_back():
    D = random_dims(16, 0).clamp(max=0.3).numpy().astype(np.float64)

    def coupled(c, d):
        c = c.clone()
        c[:, 0, 2] = d[:, 0, 2] / 2 + c[:, :, 2].mean() * 1e-3
        return c

    info = CA.analyze_rule(coupled, D)
    assert not info.batchable
    C = np.random.default_rng(0).uniform(0.1, 0.9, (4, 16, 3))
    want = [CA.ca_project_single(c, D, coupled, info, True) for c in C]
    got = CA.ca_project_many(C, D, coupled, info, True)
    for a, b in zip(want, got):
        _same(a, b, "fallback")
