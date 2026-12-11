"""
Constraint-aware projection operator CA-P_C (Algorithm 1 of the revised manuscript).

The hard preference is an *inpainting rule*  f : (centroids, dimensions) -> centroids
(hand-written or LLM-generated; it is treated as a black box).  The operator needs, for
every cuboid i,

    M_i     the axes of i that f pins,
    y0(i;.) the pinned value (f evaluated on the partial layout),
    Dep(i)  the cuboids that target reads,

and obtains all three by *querying* f (``analyze_rule``), so the same code serves manual
and LLM rules.  A layout satisfies the preference iff it is a fixed point of f.

Differences to the plain EMS operator P_C (ProjectionsThroughEMS):
  * constrained cuboids (pinned ones and the ones they depend on) are placed first,
  * a pinned cuboid is only ever placed at its pinned value - if that is infeasible it is
    reported and left unplaced, never relocated,
  * empty maximal spaces are re-cut around cuboids that were not placed at an EMS corner.
With an empty rule (M = {}) the operator *is* P_C (it delegates to it).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
import torch

EPS = 1e-3  # overlap tolerance, same as ProjectionsThroughEMS
FIT_TOL = 1e-6
PIN_TOL = 1e-4  # fixed-point tolerance for "f still holds"
_SEL = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=bool)

RuleFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _call(f: RuleFn, layouts: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Evaluate f on a stack of layouts (K,N,3) -> (K,N,3). f is applied twice so that
    chained rules written in any order reach their fixed point."""
    c = torch.as_tensor(layouts, dtype=torch.float32)
    d = torch.as_tensor(dims, dtype=torch.float32)[None].expand(c.shape[0], -1, -1)
    with torch.no_grad():
        out = f(f(c.clone(), d), d)
    out = out.detach().cpu().numpy().astype(np.float64)
    if out.shape != layouts.shape or not np.isfinite(out).all():
        raise ValueError("inpainting rule returned an invalid tensor")
    return out


@dataclass
class RuleAnalysis:
    pinned: np.ndarray  # (N,3) bool  M_i
    deps: List[set]  # Dep(i)
    constrained: np.ndarray  # (N,) bool  P = pinned cuboids and what they depend on

    @property
    def empty(self) -> bool:
        return not self.constrained.any()


def analyze_rule(f: Optional[RuleFn], dims: np.ndarray, n_probe: int = 16, seed: int = 0) -> RuleAnalysis:
    """Query the inpainting rule for M_i and Dep(i) with random probe layouts."""
    N = dims.shape[0]
    if f is None:
        return RuleAnalysis(np.zeros((N, 3), bool), [set() for _ in range(N)], np.zeros(N, bool))
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 1, size=(n_probe, N, 3))
    out = _call(f, base, dims)
    pinned = (np.abs(out - base) > 1e-6).any(axis=0)  # (N,3)

    deps = [set() for _ in range(N)]
    if pinned.any():
        # perturb one cuboid k at a time and see whose pinned value moves
        pert = np.repeat(base[:, None], N, axis=1)  # (K,N,N,3): [probe, perturbed k, item, xyz]
        new = rng.uniform(0, 1, size=(n_probe, N, 3))
        idx = np.arange(N)
        pert[:, idx, idx] = new
        out_p = _call(f, pert.reshape(-1, N, 3), dims).reshape(n_probe, N, N, 3)
        moved = (np.abs(out_p - out[:, None]) > 1e-6) & pinned[None, None]  # (K,k,i,3)
        moved = moved.any(axis=(0, 3))  # (k,i)
        for k in range(N):
            for i in np.nonzero(moved[k])[0]:
                if i != k:
                    deps[int(i)].add(int(k))
    constrained = pinned.any(axis=1)
    for i in range(N):
        if pinned[i].any():
            for k in deps[i]:
                constrained[k] = True
    return RuleAnalysis(pinned, deps, constrained)


# --------------------------------------------------------------------------- #
# geometry helpers (single candidate layout, numpy)
# --------------------------------------------------------------------------- #
def _overlaps(mins, maxs, pmin, pmax):
    """(K,) candidate boxes vs (P,) placed boxes -> (K,) overlaps any."""
    if len(pmin) == 0:
        return np.zeros(mins.shape[0], bool)
    ov = (mins[:, None] < pmax[None] - EPS) & (maxs[:, None] > pmin[None] + EPS)
    return ov.all(-1).any(-1)


def _inside(mins, maxs):
    return (mins >= -FIT_TOL).all(-1) & (maxs <= 1.001).all(-1)


def _split(ems_min, ems_max, bmin, bmax, out_min, out_max):
    """Children of one EMS around a box (same rule as ProjectionsThroughEMS)."""
    for axis in range(3):
        if bmin[axis] > ems_min[axis] + 1e-9:
            nmax = ems_max.copy()
            nmax[axis] = bmin[axis]
            if np.all(nmax - ems_min > 1e-6):
                out_min.append(ems_min.copy())
                out_max.append(nmax)
        if bmax[axis] < ems_max[axis] - 1e-9:
            nmin = ems_min.copy()
            nmin[axis] = bmax[axis]
            if np.all(ems_max - nmin > 1e-6):
                out_min.append(nmin)
                out_max.append(ems_max.copy())


@dataclass
class CAResult:
    centroids: np.ndarray  # (N,3), -1 for unplaced
    placed: np.ndarray  # (N,) bool
    infeasible: np.ndarray  # (N,) bool - constrained cuboids that could not be placed
    satisfied: bool  # every constrained cuboid placed and the layout is a fixed point of f
    order: list = field(default_factory=list)


def ca_project_single(
    C: np.ndarray,
    D: np.ndarray,
    f: Optional[RuleFn],
    info: RuleAnalysis,
    require_support: bool = False,
    support_threshold: float = 0.6,
) -> CAResult:
    """Algorithm 1 for one candidate layout. C,D: (N,3) predicted centroids / dimensions."""
    C = np.asarray(C, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    N = C.shape[0]
    fixed = np.full((N, 3), -1.0)
    placed = np.zeros(N, bool)
    infeasible = np.zeros(N, bool)
    order: list = []
    ems_min: list = [np.zeros(3)]
    ems_max: list = [np.ones(3)]
    P = info.constrained
    M = info.pinned
    deps = info.deps

    def layout_with(j, p):
        L = np.where(placed[:, None], fixed, C)
        L = np.repeat(L[None], p.shape[0], axis=0)
        L[:, j] = p
        return L

    def ems_candidates(j, pinned_axes):
        """Centroids of j at the 8 corners of every EMS it fits in (unpinned axes)."""
        if not ems_min:
            return np.zeros((0, 3)), np.zeros(0, int)
        emn, emx = np.stack(ems_min), np.stack(ems_max)
        fit = ((emx - emn + FIT_TOL >= D[j]) | pinned_axes).all(-1)  # (E,)
        lo, hi = emn[:, None, :], (emx - D[j])[:, None, :]
        mn = np.where(_SEL[None], hi, lo)  # (E,8,3)
        e_idx = np.repeat(np.arange(len(ems_min)), 8)
        keep = np.repeat(fit, 8)
        return (mn.reshape(-1, 3) + D[j] / 2)[keep], e_idx[keep]

    def supported(p, j, pmin, pmax):
        base = p[:, 2] - D[j, 2] / 2
        on_floor = np.abs(base) < EPS
        if len(pmin) == 0:
            return on_floor
        mn, mx = p - D[j] / 2, p + D[j] / 2
        ox = np.clip(np.minimum(mx[:, None, 0], pmax[None, :, 0]) - np.maximum(mn[:, None, 0], pmin[None, :, 0]), 0, None)
        oy = np.clip(np.minimum(mx[:, None, 1], pmax[None, :, 1]) - np.maximum(mn[:, None, 1], pmin[None, :, 1]), 0, None)
        touch = np.abs(base[:, None] - pmax[None, :, 2]) < EPS
        area = (ox * oy * touch).sum(1)
        return on_floor | (area >= support_threshold * D[j, 0] * D[j, 1])

    def commit(j, p, e_idx):
        bmin, bmax = p - D[j] / 2, p + D[j] / 2
        fixed[j] = p
        placed[j] = True
        order.append(int(j))
        new_min, new_max = [], []
        if e_idx is not None:  # placed at an EMS corner: P_C's update (split that EMS only)
            cut = [e_idx]
        else:  # pinned pose: re-cut every EMS the cuboid intersects
            emn, emx = np.stack(ems_min), np.stack(ems_max)
            hit = ((bmin < emx - 1e-9) & (bmax > emn + 1e-9)).all(-1)
            cut = list(np.nonzero(hit)[0])
        for e in cut:
            _split(ems_min[e], ems_max[e], bmin, bmax, new_min, new_max)
        for e in sorted(cut, reverse=True):
            del ems_min[e]
            del ems_max[e]
        ems_min.extend(new_min)
        ems_max.extend(new_max)

    def best_free(items):
        """One greedy step of P_C restricted to `items` (unconstrained cuboids)."""
        pidx = np.nonzero(placed)[0]
        pmin, pmax = fixed[pidx] - D[pidx] / 2, fixed[pidx] + D[pidx] / 2
        best = (np.inf, None, None, None)
        none_axes = np.zeros(3, bool)
        for j in items:
            p, e = ems_candidates(j, none_axes)
            if len(p) == 0:
                continue
            mn, mx = p - D[j] / 2, p + D[j] / 2
            ok = _inside(mn, mx) & ~_overlaps(mn, mx, pmin, pmax)
            if not ok.any():
                continue
            dist = np.where(ok, np.linalg.norm(p - C[j], axis=1), np.inf)
            k = int(dist.argmin())
            if dist[k] < best[0]:
                best = (dist[k], j, p[k], int(e[k]))
        return best

    while not placed.all():
        U = np.nonzero(~placed)[0]
        ready = [int(j) for j in U if all(placed[k] for k in deps[j])]
        cons = [j for j in ready if P[j]]
        if not cons and P[U].any():
            # dependency cycle among the remaining constrained cuboids: ignore Dep for them
            cons = [int(j) for j in U if P[j]]
        if not cons:
            d, j, p, e = best_free(ready)
            if j is None:
                break  # no feasible projection for the remaining (free) cuboids
            commit(j, p, e)
            continue

        # ---- constrained cuboids first (lines 8-15) ---------------------------------
        pidx = np.nonzero(placed)[0]
        pmin, pmax = fixed[pidx] - D[pidx] / 2, fixed[pidx] + D[pidx] / 2
        best = (np.inf, None, None, None)
        failed_only_dependents = False
        for j in cons:
            p, e = ems_candidates(j, M[j])
            # the inpainted pose itself is always a candidate (fully pinned cuboids)
            p = np.concatenate([p, C[j][None]], axis=0)
            e = np.concatenate([e, [-1]])
            if M[j].any():
                tgt = _call(f, layout_with(j, p), D)[:, j]  # y0(j; partial layout)
                moved = np.abs(tgt - p) > 1e-9
                p = np.where(M[j][None], tgt, p)
                e = np.where((moved & M[j][None]).any(1), -1, e)
            mn, mx = p - D[j] / 2, p + D[j] / 2
            ok = _inside(mn, mx) & ~_overlaps(mn, mx, pmin, pmax)
            if require_support:
                ok &= supported(p, j, pmin, pmax)
            if not ok.any():
                continue
            # f still holds at p (for j and everything constrained that is already placed)
            L = layout_with(j, p)
            out = _call(f, L, D)
            chk = placed & P
            chk[j] = True
            holds = (np.abs(out - L)[:, chk] <= PIN_TOL).all(axis=(1, 2))
            ok &= holds
            if not ok.any():
                continue
            # every unplaced k that reads j keeps a feasible target
            dep_ok = np.ones(len(p), bool)
            for k in U:
                if k == j or j not in deps[k] or not all(placed[q] or q == j for q in deps[k]):
                    continue
                tk = np.where(M[k][None], out[:, k], C[k][None])
                kmn, kmx = tk - D[k] / 2, tk + D[k] / 2
                in_k = ((kmn >= -FIT_TOL) & (kmx <= 1.001)) | ~M[k][None]
                good = in_k.all(-1)
                if M[k].all():
                    allmin = np.concatenate([np.repeat(pmin[None], len(p), 0), mn[:, None]], axis=1)
                    allmax = np.concatenate([np.repeat(pmax[None], len(p), 0), mx[:, None]], axis=1)
                    ov = ((kmn[:, None] < allmax - EPS) & (kmx[:, None] > allmin + EPS)).all(-1).any(-1)
                    good &= ~ov
                dep_ok &= good
            if (ok & ~dep_ok).any() and not (ok & dep_ok).any():
                failed_only_dependents = True
            ok &= dep_ok
            if not ok.any():
                continue
            dist = np.where(ok, np.linalg.norm(p - C[j], axis=1), np.inf)
            k = int(dist.argmin())
            if dist[k] < best[0]:
                best = (dist[k], j, p[k], None if e[k] < 0 else int(e[k]))

        if best[1] is None:
            free = [int(j) for j in U if not P[j]]
            if failed_only_dependents and free:  # deferral (line 17)
                d, j, p, e = best_free(free)
                if j is not None:
                    commit(j, p, e)
                    continue
            infeasible[[j for j in U if P[j]]] = True  # line 18: never relocated
            break
        commit(best[1], best[2], best[3])

    satisfied = bool(placed[P].all())
    if satisfied and f is not None and P.any():
        L = np.where(placed[:, None], fixed, C)[None]
        out = _call(f, L, D)
        satisfied = bool((np.abs(out - L)[0, placed & P] <= PIN_TOL).all())
    return CAResult(fixed, placed, infeasible, satisfied, order)


# --------------------------------------------------------------------------- #
# batch front-end
# --------------------------------------------------------------------------- #
def _worker(args):
    spec, C, D, info, require_support = args
    torch.set_num_threads(1)
    f = spec.build() if spec is not None else None
    res = [ca_project_single(c, D, f, info, require_support) for c in C]
    return (
        np.stack([r.centroids for r in res]),
        np.stack([r.placed for r in res]),
        np.array([r.satisfied for r in res]),
    )


def ca_project(centroids, dims, spec, pool=None, require_support: bool = False, n_tasks: int = 32):
    """
    CA-P_C for a batch of candidates of one instance.

    centroids : (B,N,3) tensor (inpainted diffusion output)
    dims      : (B,N,3) tensor (all rows identical - one instance)
    spec      : picklable object with ``.build() -> f(centroids, dims)``, or None
    pool      : optional multiprocessing pool (candidates are independent)

    returns projected centroids (B,N,3), placed mask (B,N), satisfied (B,) and the
    (B,N) mask of constrained cuboids (pinned ones and their dependencies), which the
    constraint-aware stabilization treats as immovable.
    """
    from BPP_experiments.inference.pipeline import project

    device = centroids.device
    B, N, _ = centroids.shape
    D = dims[0].detach().cpu().numpy().astype(np.float64)
    f = spec.build() if spec is not None else None
    info = analyze_rule(f, D)
    if info.empty:  # M = {}: CA-P_C reduces exactly to P_C
        c, m = project(centroids, dims, "EMS")
        return c, m, torch.ones(B, dtype=torch.bool, device=device), torch.zeros_like(m)
    C = centroids.detach().cpu().numpy().astype(np.float64)
    if pool is None:
        outs = [_worker((spec, C, D, info, require_support))]
    else:
        chunks = np.array_split(np.arange(B), min(n_tasks, B))
        outs = pool.map(_worker, [(spec, C[i], D, info, require_support) for i in chunks])
    cen = torch.as_tensor(np.concatenate([o[0] for o in outs]), dtype=torch.float32, device=device)
    plc = torch.as_tensor(np.concatenate([o[1] for o in outs]), device=device)
    sat = torch.as_tensor(np.concatenate([o[2] for o in outs]), device=device)
    immovable = torch.as_tensor(info.constrained, device=device)[None].expand(B, N) & plc
    return cen, plc, sat, immovable
