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


def _call(f: RuleFn, layouts: np.ndarray, dims: np.ndarray, twice: bool = True) -> np.ndarray:
    """Evaluate f on a stack of layouts (K,N,3) -> (K,N,3). f is applied twice so that
    chained rules written in any order reach their fixed point (``twice=False`` skips the second
    application; only valid for a rule that ``analyze_rule`` found idempotent)."""
    c = torch.as_tensor(layouts, dtype=torch.float32)
    d = torch.as_tensor(dims, dtype=torch.float32)[None].expand(c.shape[0], -1, -1)
    with torch.no_grad():
        out = f(c.clone(), d)
        if twice:
            out = f(out, d)
    out = out.detach().cpu().numpy().astype(np.float64)
    if out.shape != layouts.shape or not np.isfinite(out).all():
        raise ValueError("inpainting rule returned an invalid tensor")
    return out


@dataclass
class RuleAnalysis:
    pinned: np.ndarray  # (N,3) bool  M_i
    deps: List[set]  # Dep(i)
    constrained: np.ndarray  # (N,) bool  P = pinned cuboids and what they depend on
    # f(f(x)) == f(x) bit for bit on every probe layout -> the second application is skipped (BPP_CA_IDEMPOTENT=0 disables)
    idempotent: bool = False
    # f(concat(x, y)) == concat(f(x), f(y)) bit for bit on the probes -> rule calls of several candidates can share one call
    batchable: bool = False

    @property
    def twice(self) -> bool:
        return not self.idempotent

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
    probes = [(base, out)]

    deps = [set() for _ in range(N)]
    if pinned.any():
        # perturb one cuboid k at a time and see whose pinned value moves
        pert = np.repeat(base[:, None], N, axis=1)  # (K,N,N,3): [probe, perturbed k, item, xyz]
        new = rng.uniform(0, 1, size=(n_probe, N, 3))
        idx = np.arange(N)
        pert[:, idx, idx] = new
        out_p = _call(f, pert.reshape(-1, N, 3), dims).reshape(n_probe, N, N, 3)
        probes.append((pert.reshape(-1, N, 3), out_p.reshape(-1, N, 3)))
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
    idem, batchable = False, False
    if pinned.any():
        import os

        # idempotent: one application already reaches the fixed point (checked bit for bit on all probes)
        idem = os.environ.get("BPP_CA_IDEMPOTENT", "1") != "0" and all(
            np.array_equal(o1, _call(f, x, dims, twice=False)) for x, o1 in probes
        )
        # batchable: the rule treats batch rows independently (checked on ragged splits of the probes)
        x, o1 = probes[-1]
        cuts = [0, 1, 4, 5, 18, len(x)]
        parts = [_call(f, x[a:b], dims) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
        batchable = np.array_equal(np.concatenate(parts), o1)
    return RuleAnalysis(pinned, deps, constrained, idempotent=idem, batchable=batchable)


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
    # set only by ca_project_single(stop_before_free=True): the constrained phase is done and the remaining
    # (free) cuboids still have to be placed by the plain greedy loop, starting from these free spaces
    pending: bool = False
    ems_min: Optional[np.ndarray] = None  # (E,3) free spaces in list order
    ems_max: Optional[np.ndarray] = None


def _ca_steps(
    C: np.ndarray,
    D: np.ndarray,
    f: Optional[RuleFn],
    info: RuleAnalysis,
    require_support: bool = False,
    support_threshold: float = 0.6,
    stop_before_free: bool = False,
) -> CAResult:
    """Algorithm 1 for one candidate layout. C,D: (N,3) predicted centroids / dimensions.

    stop_before_free: return as soon as every constrained cuboid is placed (the loop would now only run the plain
    greedy ``best_free`` steps), with ``pending=True`` and the free-space list, so that phase can run elsewhere
    (``ca_free_cuda``). Not reached (``pending=False``) if the constrained phase fails or everything is placed."""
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
            if stop_before_free:
                zeros3 = np.zeros((0, 3))
                return CAResult(
                    fixed, placed, infeasible, False, order, pending=True,
                    ems_min=np.stack(ems_min) if ems_min else zeros3,
                    ems_max=np.stack(ems_max) if ems_max else zeros3,
                )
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
                tgt = (yield layout_with(j, p))[:, j]  # y0(j; partial layout)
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
            out = yield L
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
        out = yield L
        satisfied = bool((np.abs(out - L)[0, placed & P] <= PIN_TOL).all())
    return CAResult(fixed, placed, infeasible, satisfied, order)


def ca_project_single(C, D, f, info, require_support=False, support_threshold=0.6, stop_before_free=False):
    """Algorithm 1 for one candidate (see ``_ca_steps``); the rule is called once per request."""
    gen = _ca_steps(C, D, f, info, require_support, support_threshold, stop_before_free)
    try:
        req = next(gen)
        while True:
            req = gen.send(_call(f, req, np.asarray(D, dtype=np.float64), info.twice))
    except StopIteration as stop:
        return stop.value


def ca_project_many(C, D, f, info, require_support=False, support_threshold=0.6, stop_before_free=False):
    """CA-P_C for several candidates of one instance, with the rule calls of all candidates batched.

    Every candidate runs its own ``_ca_steps`` generator, which yields a stack of layouts whenever it needs the rule.
    All pending requests are concatenated and evaluated with ONE call of f, and the rows are handed back. The
    candidates' decisions never depend on each other, so the results equal ``ca_project_single`` per candidate bit
    for bit, as long as f treats batch rows independently (``info.batchable``, probed in ``analyze_rule``;
    otherwise this falls back to one candidate at a time). BPP_CA_BATCH=0 forces the fallback."""
    import os

    D = np.asarray(D, dtype=np.float64)
    if f is None or not info.batchable or len(C) < 2 or os.environ.get("BPP_CA_BATCH", "1") == "0":
        return [ca_project_single(c, D, f, info, require_support, support_threshold, stop_before_free) for c in C]
    gens = [_ca_steps(c, D, f, info, require_support, support_threshold, stop_before_free) for c in C]
    results = [None] * len(gens)
    pending = {}  # candidate -> its current request
    for i, g in enumerate(gens):
        try:
            pending[i] = next(g)
        except StopIteration as stop:
            results[i] = stop.value
    while pending:
        ids = list(pending)
        sizes = [len(pending[i]) for i in ids]
        out = _call(f, np.concatenate([pending[i] for i in ids]), D, info.twice)
        pending = {}
        for i, rows in zip(ids, np.split(out, np.cumsum(sizes)[:-1])):
            try:
                pending[i] = gens[i].send(rows)
            except StopIteration as stop:
                results[i] = stop.value
    return results


# --------------------------------------------------------------------------- #
# batch front-end
# --------------------------------------------------------------------------- #
def _gpu_free_phase(device) -> bool:
    """Run the free phase on the GPU when the candidates live on a CUDA device (BPP_CA_CUDA=0 disables)."""
    import os

    if os.environ.get("BPP_CA_CUDA", "1") == "0" or device.type != "cuda":
        return False
    try:
        from BPP_experiments.inference.projections import _load_ems_cuda

        _load_ems_cuda()
        return True
    except Exception as e:  # no nvcc / build failure
        import warnings

        warnings.warn(f"CUDA CA-P_C free phase unavailable, using the CPU path: {e}")
        return False


def _worker(args):
    spec, C, D, info, require_support = args
    torch.set_num_threads(1)
    f = spec.build() if spec is not None else None
    res = ca_project_many(C, D, f, info, require_support)
    return (
        np.stack([r.centroids for r in res]),
        np.stack([r.placed for r in res]),
        np.array([r.satisfied for r in res]),
    )


def _worker_phase1(args):
    """Constrained phase only (calls the rule): returns one CAResult per candidate (pending=True -> free phase left)."""
    spec, C, D, info, require_support = args
    torch.set_num_threads(1)
    f = spec.build() if spec is not None else None
    return ca_project_many(C, D, f, info, require_support, stop_before_free=True)


def _free_phase_gpu(results, C, D, f, info, device):
    """Finish the candidates whose constrained phase is done by running the free phase in one GPU launch.

    results : list of CAResult from ``ca_project_single(stop_before_free=True)`` (one per candidate)
    returns fixed (B,N,3) float64, placed (B,N), satisfied (B,) - same values ca_project_single would return.
    """
    from BPP_experiments.inference.projections import ca_free_cuda

    B, N, _ = C.shape
    fixed = np.stack([r.centroids for r in results])
    placed = np.stack([r.placed for r in results])
    sat = np.zeros(B, bool)
    pend = [i for i, r in enumerate(results) if r.pending and len(r.ems_min) <= 256]
    redo = [i for i, r in enumerate(results) if r.pending and len(r.ems_min) > 256]

    if pend:
        E = max(1, max(len(results[i].ems_min) for i in pend))
        emn = np.zeros((len(pend), E, 3))
        emx = np.zeros((len(pend), E, 3))
        en = np.zeros(len(pend), np.int32)
        for row, i in enumerate(pend):
            n = len(results[i].ems_min)
            emn[row, :n], emx[row, :n], en[row] = results[i].ems_min, results[i].ems_max, n
        t = lambda a, **kw: torch.as_tensor(a, device=device, **kw)
        Dd = np.broadcast_to(D, (len(pend), N, 3))
        fx, pl, ov = ca_free_cuda(
            t(C[pend]), t(np.ascontiguousarray(Dd)), t(fixed[pend]), t(placed[pend]),
            t(emn), t(emx), t(en),
        )
        fx, pl, ov = fx.cpu().numpy(), pl.cpu().numpy(), ov.cpu().numpy()
        for row, i in enumerate(pend):
            if ov[row]:
                redo.append(i)
            else:
                fixed[i], placed[i] = fx[row], pl[row]
        ok_idx = [i for row, i in enumerate(pend) if not ov[row]]
        # satisfied: every constrained cuboid is placed (we are past the constrained phase) and the layout is a
        # fixed point of f - one batched call instead of one per candidate
        P = info.constrained
        sat[ok_idx] = True
        if ok_idx and f is not None and P.any():
            L = np.where(placed[ok_idx][..., None], fixed[ok_idx], C[ok_idx])
            out = _call(f, L, D, info.twice)
            sat[ok_idx] = (np.abs(out - L)[:, P] <= PIN_TOL).all(axis=(1, 2))
    for i in redo:  # free-space list too long for the kernel: run the whole candidate on the CPU
        r = ca_project_single(C[i], D, f, info)
        fixed[i], placed[i], sat[i] = r.centroids, r.placed, r.satisfied
    for i, r in enumerate(results):  # constrained phase failed / nothing left to do: already final
        if not r.pending:
            sat[i] = r.satisfied
    return fixed, placed, sat


def _n_chunks(pool, B, n_tasks):
    """Candidates are split over the pool; a chunk shares its rule calls, so use one chunk per worker, not per candidate."""
    return max(1, min(n_tasks, B, getattr(pool, "_processes", None) or n_tasks))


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
    if _gpu_free_phase(device):
        # hybrid: constrained phase on the CPU (calls the rule), free phase on the GPU in a single launch
        if pool is None:
            results = _worker_phase1((spec, C, D, info, require_support))
        else:
            chunks = np.array_split(np.arange(B), _n_chunks(pool, B, n_tasks))
            results = [r for part in pool.map(_worker_phase1, [(spec, C[i], D, info, require_support) for i in chunks])
                       for r in part]
        fixed, placed, sat = _free_phase_gpu(results, C, D, f, info, device)
        cen = torch.as_tensor(fixed, dtype=torch.float32, device=device)
        plc = torch.as_tensor(placed, device=device)
        sat = torch.as_tensor(sat, device=device)
        immovable = torch.as_tensor(info.constrained, device=device)[None].expand(B, N) & plc
        return cen, plc, sat, immovable
    if pool is None:
        outs = [_worker((spec, C, D, info, require_support))]
    else:
        chunks = np.array_split(np.arange(B), _n_chunks(pool, B, n_tasks))
        outs = pool.map(_worker, [(spec, C[i], D, info, require_support) for i in chunks])
    cen = torch.as_tensor(np.concatenate([o[0] for o in outs]), dtype=torch.float32, device=device)
    plc = torch.as_tensor(np.concatenate([o[1] for o in outs]), device=device)
    sat = torch.as_tensor(np.concatenate([o[2] for o in outs]), device=device)
    immovable = torch.as_tensor(info.constrained, device=device)[None].expand(B, N) & plc
    return cen, plc, sat, immovable
