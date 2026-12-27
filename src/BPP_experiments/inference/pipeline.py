"""
DiffusionPack inference pipeline (Algorithm 2 of the manuscript), written as small
composable stages so that every experiment in the paper can swap exactly
one stage and keep the rest identical:

    centroid source  ->  [inpaint | guidance]  ->  projection  ->  stabilization
                     ->  60 % support filter   ->  best-of-B selection

* ``sample_centroids``      diffusion prior (DDPM / DDIM), optional inpainting + guidance
* ``uniform_centroids`` /
  ``gaussian_centroids``    the no-prior controls
* ``project``               CP / EP / EMS / None (Diffusion-Only)
* ``finalize``              stabilization + metrics + per-metric best-of-B selection
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch

from BPP_experiments.inference.metrics import PackingMetrics
from BPP_experiments.inference.projections import (
    ProjectionsThroughEMSCuda,
    ProjectionsThroughEMSVectorized,
    ProjectionsThroughPoints,
    stabilize_cuda,
    resolve_support_and_project_vectorized,
)

SUPPORT_THRESHOLD = 0.6
_METRICS = PackingMetrics()


# --------------------------------------------------------------------------- #
# Noise schedule (identical to models/diffusion.py::DDPM, cosine)
# --------------------------------------------------------------------------- #
def cosine_alphas_cumprod(num_training_steps: int = 500, s: float = 0.008) -> torch.Tensor:
    t = np.linspace(0, num_training_steps, num_training_steps + 1)
    f_t = np.cos((t / num_training_steps + s) / (1 + s) * (np.pi / 2)) ** 2
    betas = np.clip(1 - (f_t[1:] / f_t[:-1]), 0, 0.999)
    betas = torch.tensor(betas, dtype=torch.float32)
    return torch.cumprod(1.0 - betas, 0)


@dataclass
class SamplerConfig:
    sample_size: int = 512
    num_training_steps: int = 500
    num_sampling_steps: int = 250
    sampler: str = "ddpm"  # "ddpm" (paper protocol) or "ddim"
    clip_min: float = 0.0
    clip_max: float = 1.0
    # guidance weights: the B candidates are split into `lambda_groups` equal groups,
    # each sampled with one lambda from linspace(lambda_min, lambda_max, lambda_groups)
    lambda_min: float = 1.0
    lambda_max: float = 25.0
    lambda_groups: int = 16


def lambda_grid(cfg: SamplerConfig, device) -> torch.Tensor:
    """(B,1,1) guidance weights: a fixed grid, identical for every instance and rule."""
    B, G = cfg.sample_size, cfg.lambda_groups
    if B % G != 0:
        raise ValueError("sample_size must be divisible by lambda_groups")
    lam = torch.linspace(cfg.lambda_min, cfg.lambda_max, G, device=device)
    return lam.repeat_interleave(B // G).view(B, 1, 1)


def _model_eps(model, x, dims, t_train, device):
    with torch.no_grad(), torch.autocast(
        "cuda", enabled=str(device).startswith("cuda"), dtype=torch.float16
    ):
        eps = model(x, dims, torch.tensor([t_train], device=device))
    return eps.float()


def sample_centroids(
    model,
    dimensions: torch.Tensor,
    cfg: SamplerConfig,
    device: str,
    seed: int,
    inpaint_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    cost_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    step_hook: Optional[Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """
    Reverse diffusion for one instance.

    dimensions : (N,3) item sizes (unit container).
    inpaint_fn : hard preference, x <- f(x, dims) after every denoising step (Eq. 2).
    cost_fn    : soft preference, (B,N,3),(B,N,3) -> (B,) or (B,N) differentiable cost;
                 the posterior mean is shifted by  Sigma_t * g,  g = -lambda * grad cost
                 evaluated at the mean (Eqs. 3-4 / Algorithm 2, lines 5-8).
    step_hook  : optional (i, x, dims) -> x, called after inpainting with the number of
                 remaining steps i (used for the projection-timing ablation).
    returns    : (B,N,3) centroids x_0 (before projection).
    """
    gen = torch.Generator(device=device).manual_seed(int(seed))
    B = cfg.sample_size
    dims = dimensions.to(device=device, dtype=torch.float32)[None].repeat(B, 1, 1)
    x = torch.randn(dims.shape, generator=gen, device=device)

    acp = cosine_alphas_cumprod(cfg.num_training_steps).to(device)
    stride = cfg.num_training_steps // cfg.num_sampling_steps
    timesteps = (np.arange(0, cfg.num_sampling_steps) * stride)[::-1]
    lam = lambda_grid(cfg, device) if cost_fn is not None else None

    for pos, t in enumerate(timesteps):
        t = int(t)
        prev_t = t - stride
        a_t = acp[t]
        a_prev = acp[prev_t] if prev_t >= 0 else torch.tensor(1.0, device=device)
        eps = _model_eps(model, x, dims, t, device)
        x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(cfg.clip_min, cfg.clip_max)

        if cfg.sampler == "ddpm":
            cur_alpha = a_t / a_prev
            cur_beta = 1 - cur_alpha
            mean = (a_prev.sqrt() * cur_beta / (1 - a_t)) * x0 + (
                cur_alpha.sqrt() * (1 - a_prev) / (1 - a_t)
            ) * x
            var = ((1 - a_prev) / (1 - a_t) * cur_beta).clamp(min=1e-20)
            if cost_fn is not None:
                mean = mean - var * lam * cost_gradient(cost_fn, mean, dims)
            if t > 0:
                noise = torch.randn(x.shape, generator=gen, device=device)
                x = mean + var.sqrt() * noise
            else:
                x = mean
        elif cfg.sampler == "ddim":
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
            if cost_fn is not None:
                var = ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).clamp(min=1e-20)
                x = x - var * lam * cost_gradient(cost_fn, x, dims)
        else:
            raise ValueError(cfg.sampler)

        if inpaint_fn is not None:
            x = inpaint_fn(x, dims)
        if step_hook is not None:
            x = step_hook(cfg.num_sampling_steps - 1 - pos, x, dims)
    return x


def cost_gradient(cost_fn, x: torch.Tensor, dims: torch.Tensor) -> torch.Tensor:
    """d cost / d x, summed over whatever shape the cost returns; NaNs are zeroed."""
    with torch.enable_grad():
        xg = x.detach().clone().requires_grad_(True)
        cost = cost_fn(xg, dims)
        (grad,) = torch.autograd.grad(cost.sum(), xg, allow_unused=True)
    if grad is None:
        return torch.zeros_like(x)
    return torch.nan_to_num(grad.detach(), nan=0.0, posinf=0.0, neginf=0.0)


# --------------------------------------------------------------------------- #
# No-prior controls
# --------------------------------------------------------------------------- #
def uniform_centroids(dimensions, sample_size, device, seed, container=(1.0, 1.0, 1.0)):
    """Centroids drawn uniformly in [0,L]x[0,W]x[0,H]."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    N = dimensions.shape[0]
    u = torch.rand((sample_size, N, 3), generator=gen, device=device)
    return u * torch.tensor(container, device=device)


def gaussian_centroids(dimensions, sample_size, device, seed):
    """The sampler's initial noise x_T ~ N(0, I): zero denoising steps."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    N = dimensions.shape[0]
    return torch.randn((sample_size, N, 3), generator=gen, device=device)


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #
def _chunked(fn, centroids, dims, chunk):
    outs, masks = [], []
    for s in range(0, centroids.shape[0], chunk):
        c, m = fn(centroids[s : s + chunk].clone(), dims[s : s + chunk].clone())
        outs.append(c)
        masks.append(m)
    return torch.cat(outs), torch.cat(masks)


def diffusion_only_cleanup(centroids, dims, overlap_eps: float = 1e-3):
    """
    'Diffusion-Only' post-processing (Table III, "No projections"): raw samples are not
    feasible, so cuboids that leave the container or overlap an already kept cuboid are
    removed (greedy, bottom-up), then the rest is dropped downward by stabilization.
    """
    B, N, _ = centroids.shape
    mins, maxs = centroids - dims / 2, centroids + dims / 2
    inside = (mins >= -overlap_eps).all(-1) & (maxs <= 1 + overlap_eps).all(-1)
    order = centroids[..., 2].argsort(dim=1)
    kept = torch.zeros((B, N), dtype=torch.bool, device=centroids.device)
    ar = torch.arange(B, device=centroids.device)
    for k in range(N):
        i = order[:, k]
        mn, mx = mins[ar, i][:, None, :], maxs[ar, i][:, None, :]
        ov = ((mn < maxs - overlap_eps) & (mx > mins + overlap_eps)).all(-1) & kept
        kept[ar, i] = inside[ar, i] & ~ov.any(-1)
    return centroids, kept


_CUDA_EMS_OK = None  # None = not tried yet; False = unavailable (no nvcc / build failed / disabled)


def _cuda_ems_usable(centroids, dims, env="BPP_EMS_CUDA") -> bool:
    """Use the CUDA EMS kernel for float32 CUDA input with N <= 64. Set BPP_EMS_CUDA=0 to disable.
    The extension is JIT-built on first use; if that fails we warn once and use the vectorized op."""
    global _CUDA_EMS_OK
    import os

    if _CUDA_EMS_OK is False or os.environ.get(env, "1") == "0":
        return False
    if not (centroids.is_cuda and centroids.dtype == torch.float32 == dims.dtype and centroids.shape[1] <= 64):
        return False
    if _CUDA_EMS_OK is None:
        try:
            from BPP_experiments.inference.projections import _load_ems_cuda

            _load_ems_cuda()
            _CUDA_EMS_OK = True
        except Exception as e:  # no nvcc / unsupported GPU / compile error
            import warnings

            warnings.warn(f"CUDA EMS kernel unavailable, using the vectorized op instead: {e}")
            _CUDA_EMS_OK = False
    return _CUDA_EMS_OK


def project(centroids: torch.Tensor, dims: torch.Tensor, method: str = "EMS", chunk: int = 128):
    """
    Greedy keypoint projection P_C. Returns (projected centroids, placed mask).
    method: "EMS" | "EP" | "CP" | "None" (Diffusion-Only clean-up).
    """
    if method == "EMS":
        if _cuda_ems_usable(centroids, dims):
            # one kernel launch for all rows (bit-exact with the reference); no chunking needed
            return ProjectionsThroughEMSCuda().project_cuboids_2(centroids, dims, {})
        op = ProjectionsThroughEMSVectorized(max_ems=None)
        return _chunked(lambda c, d: op.project_cuboids_2(c, d, {}), centroids, dims, chunk)
    if method in ("CP", "EP"):
        op = ProjectionsThroughPoints(method)
        dev = centroids.device
        c, m = _chunked(
            lambda c, d: op.project_cuboids_2(c, d, {}), centroids.cpu(), dims.cpu(), chunk
        )
        return c.to(dev), m.to(dev)
    if method == "None":
        return diffusion_only_cleanup(centroids, dims)
    raise ValueError(f"unknown projection method {method!r}")


# --------------------------------------------------------------------------- #
# Stabilization + selection
# --------------------------------------------------------------------------- #
def stabilize(
    centroids,
    dims,
    placed_mask,
    immovable: Optional[torch.Tensor] = None,
    max_iters: int = 5,
    support_threshold: float = SUPPORT_THRESHOLD,
    xy_overlap_tolerance: float = 0.05,
):
    """
    Stabilization step of Algorithm 2 (line 16): drop cuboids downward until they rest on
    the floor or on another cuboid, and remove cuboids supported on < 60 % of their base.

    immovable : optional (B,N) bool. Constraint-aware variant - these cuboids are never
                moved and never removed. A candidate whose immovable cuboid is unsupported
                is flagged in the returned ``discard`` mask instead.
    returns   : centroids, placed_mask, support (B,N), discard (B,)
    """
    placed_mask = placed_mask.clone().bool()
    if immovable is None and max_iters <= 5 and _cuda_ems_usable(centroids, dims, env="BPP_STAB_CUDA"):
        c, m, sup = stabilize_cuda(centroids, dims, placed_mask, max_iters, support_threshold, xy_overlap_tolerance)
        return c, m, sup, torch.zeros(c.shape[0], dtype=torch.bool, device=c.device)
    if immovable is None:
        immovable = torch.zeros_like(placed_mask)
    immovable = immovable & placed_mask

    def drop(c, m):
        new_c, _ = resolve_support_and_project_vectorized(
            c, dims, m, xy_overlap_tolerance=xy_overlap_tolerance
        )
        return torch.where(immovable[..., None], c, new_c)

    def support(c, m):
        return _METRICS.calculate_support_area_metric(c, dims, m)[1]

    centroids = drop(centroids, placed_mask)
    sup = support(centroids, placed_mask)
    for _ in range(max_iters):
        unstable = placed_mask & (sup < support_threshold) & ~immovable
        if not unstable.any():
            break
        placed_mask = placed_mask & ~unstable
        centroids = drop(centroids, placed_mask)
        sup = support(centroids, placed_mask)
    discard = (immovable & (sup < support_threshold)).any(dim=1)
    return centroids, placed_mask, sup, discard


@dataclass
class Finalized:
    centroids: torch.Tensor  # (B,N,3)
    placed: torch.Tensor  # (B,N) bool
    stable: torch.Tensor  # (B,) every placed cuboid has >= 60 % support
    ur: torch.Tensor  # (B,)
    pd: torch.Tensor  # (B,)
    count: torch.Tensor  # (B,)


def is_feasible(centroids, dims, placed, eps: float = 1e-3) -> torch.Tensor:
    """(B,) True if all placed cuboids are inside the unit container and pairwise
    non-overlapping (same 1e-3 tolerance as the projection operators)."""
    mins, maxs = centroids - dims / 2, centroids + dims / 2
    inside = ((mins >= -eps).all(-1) & (maxs <= 1 + eps).all(-1)) | ~placed
    ov = ((mins[:, :, None] < maxs[:, None] - eps) & (maxs[:, :, None] > mins[:, None] + eps)).all(-1)
    pair = placed[:, :, None] & placed[:, None, :]
    pair = pair & ~torch.eye(placed.shape[1], dtype=torch.bool, device=placed.device)
    return inside.all(dim=1) & ~(ov & pair).any(dim=(1, 2))


def finalize(centroids, dims, placed_mask, immovable=None, xy_overlap_tolerance=0.05) -> Finalized:
    """Stabilize, apply the 60 % support filter and compute UR / PD / item count.
    Candidates that are not geometrically feasible after stabilization are never
    eligible for selection."""
    with contextlib.redirect_stdout(io.StringIO()):
        centroids, placed, sup, discard = stabilize(
            centroids, dims, placed_mask, immovable, xy_overlap_tolerance=xy_overlap_tolerance
        )
    stable = (~placed | (sup >= SUPPORT_THRESHOLD)).all(dim=1) & placed.any(dim=1) & ~discard
    stable = stable & is_feasible(centroids, dims, placed)
    ur = _METRICS.calculate_UR(centroids, dims, placed)
    pd = _METRICS.calculate_packing_density(centroids, dims, placed)
    count = placed.sum(dim=1)
    ur = torch.where(placed.any(dim=1), ur, torch.zeros_like(ur))
    return Finalized(centroids, placed, stable, ur, pd, count)


def select_best(fin: Finalized, eligible: Optional[torch.Tensor] = None) -> dict:
    """
    Best-of-B selection. Each metric is reported for the candidate that maximizes it
    (UR from the highest-UR candidate, PD from the highest-PD one, ...), over candidates
    that pass the support filter (and `eligible`, e.g. preference satisfaction).
    """
    ok = fin.stable if eligible is None else (fin.stable & eligible)
    n_ok = int(ok.sum())
    if n_ok == 0:
        return {"n_eligible": 0, "ur": float("nan"), "pd": float("nan"), "acp": float("nan"),
                "best_ur_index": -1}
    neg = torch.full_like(fin.ur, -1.0)
    ur = torch.where(ok, fin.ur, neg)
    pd = torch.where(ok, fin.pd, neg)
    cnt = torch.where(ok, fin.count.float(), neg)
    return {
        "n_eligible": n_ok,
        "ur": float(ur.max()),
        "pd": float(pd.max()),
        "acp": float(cnt.max()),
        "best_ur_index": int(ur.argmax()),
    }
