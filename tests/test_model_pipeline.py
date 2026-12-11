"""End-to-end checks with the released checkpoints (skipped if ckpt/ is missing)."""
import os
import pickle

import numpy as np
import pytest
import torch

from BPP_experiments.inference import pipeline as P
from BPP_experiments.inference.ca_projection import ca_project
from BPP_experiments.inference.inference_utils import load_model
from BPP_experiments.preferences.rules import RuleSpec

CFG = P.SamplerConfig(sample_size=16, num_sampling_steps=50, sampler="ddim")


@pytest.fixture(scope="module")
def model16(ckpt_dir):
    d = os.path.join(ckpt_dir, "16_final")
    return load_model(d, os.path.join(d, "16_final.pth"), device="cpu")


@pytest.fixture(scope="module")
def csd_dims(bench_dir):
    with open(os.path.join(bench_dir, "BM16_seed0.pickle"), "rb") as fh:
        data = pickle.load(fh)["data"]
    item = next(np.asarray(x) for x in data if len(x) == 16)
    return torch.tensor(item[:, 1, :], dtype=torch.float32)


@pytest.mark.ckpt
def test_checkpoint_loads_without_flash_attn_and_is_permutation_equivariant(model16):
    g = torch.Generator().manual_seed(0)
    x, d = torch.randn(2, 12, 3, generator=g), torch.rand(2, 12, 3, generator=g)
    t = torch.tensor([100])
    with torch.no_grad():
        out = model16(x, d, t)
        perm = torch.randperm(12, generator=g)
        out_p = model16(x[:, perm], d[:, perm], t)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.allclose(out[:, perm], out_p, atol=1e-4)  # no positional encoding


@pytest.mark.ckpt
@pytest.mark.data
def test_diffusion_prior_beats_random_prior_on_csd(model16, csd_dims):
    dims = csd_dims[None].repeat(CFG.sample_size, 1, 1)
    x0 = P.sample_centroids(model16, csd_dims, CFG, "cpu", seed=0)
    c, m = P.project(x0, dims, "EMS")
    ours = P.select_best(P.finalize(c, dims, m))
    rnd = P.uniform_centroids(csd_dims, CFG.sample_size, "cpu", 0)
    c, m = P.project(rnd, dims, "EMS")
    ctrl = P.select_best(P.finalize(c, dims, m))
    assert ours["ur"] > 0.9
    assert ours["ur"] > ctrl["ur"] and ours["acp"] >= ctrl["acp"]


@pytest.mark.ckpt
@pytest.mark.data
def test_sampling_is_deterministic_given_seed(model16, csd_dims):
    a = P.sample_centroids(model16, csd_dims, CFG, "cpu", seed=3)
    b = P.sample_centroids(model16, csd_dims, CFG, "cpu", seed=3)
    c = P.sample_centroids(model16, csd_dims, CFG, "cpu", seed=4)
    assert torch.equal(a, b) and not torch.equal(a, c)


@pytest.mark.ckpt
@pytest.mark.data
def test_hard_preference_end_to_end(model16, csd_dims):
    """Inpainting + CA projection + CA stabilization: returned packings keep the pin."""
    spec = RuleSpec([{"type": "corner", "a": 5, "sx": "right", "sy": "back"}])
    dims = csd_dims[None].repeat(CFG.sample_size, 1, 1)
    x0 = P.sample_centroids(model16, csd_dims, CFG, "cpu", seed=1, inpaint_fn=spec.build())
    assert spec.check(x0, dims, torch.ones(x0.shape[:2], dtype=torch.bool)).all()  # Eq. 2
    c, m, sat, imm = ca_project(x0, dims, spec)
    fin = P.finalize(c, dims, m, immovable=imm)
    ok = fin.stable & sat
    assert ok.any()
    assert spec.check(fin.centroids, dims, fin.placed)[ok].all()


@pytest.mark.ckpt
@pytest.mark.data
def test_guidance_moves_samples_towards_the_soft_preference(model16, csd_dims):
    spec = RuleSpec([{"type": "wall", "a": 5, "side": "right"}])
    cfg = P.SamplerConfig(sample_size=16, num_sampling_steps=50, sampler="ddpm")
    dims = csd_dims[None].repeat(cfg.sample_size, 1, 1)
    plain = P.sample_centroids(model16, csd_dims, cfg, "cpu", seed=2)
    guided = P.sample_centroids(model16, csd_dims, cfg, "cpu", seed=2, cost_fn=spec.cost())
    cost = spec.cost()
    assert cost(guided, dims).mean() < cost(plain, dims).mean()
