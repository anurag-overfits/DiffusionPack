"""
Step-by-step trace of the greedy EMS projection (paper Alg. 1, plain P_C).

This is a *reference-faithful, single-instance* re-implementation of
``ProjectionsThroughEMS.project_cuboids_2`` in float32 numpy that records what the algorithm
does at every step, so it can be visualised (``scripts/visualize_projection.py``) and used as a
readable oracle when porting the algorithm to CUDA.

Same rules as the reference: tolerances, candidate enumeration order (item asc, EMS list order,
corner k) and first-index tie-breaking.  ``tests/test_projection_trace.py`` checks that its
output equals the reference.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

# 8 corner anchors: per axis 0 -> EMS low corner, 1 -> EMS high corner (ems_max - dim).
CORNER_SEL = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=bool)

FIT_TOL = 1e-6
INSIDE_LO = -1e-6
INSIDE_HI = 1.001
OVERLAP_EPS = 1e-3
SPLIT_GAP = 1e-9
SPLIT_MIN = 1e-6


@dataclass
class Step:
    index: int  # 0-based placement step
    item: int  # which cuboid was placed
    ems_id: int  # creation stamp of the chosen free space (stable across steps)
    corner: int  # which of the 8 corners of that free space (index into CORNER_SEL)
    box_min: np.ndarray  # (3,) placed box, min corner
    box_max: np.ndarray  # (3,)
    centroid: np.ndarray  # (3,) projected centroid
    predicted: np.ndarray  # (3,) the diffusion model's centroid for this item
    distance: float  # ||projected - predicted||_2  (the greedy objective)
    n_candidates: int  # feasible (item, EMS, corner) candidates this step
    ems_before: list  # [(id, min, max)] live free spaces before placing
    ems_after: list  # [(id, min, max)] live free spaces after the split
    chosen_ems: tuple  # (id, min, max) of the free space that was split


@dataclass
class Trace:
    centroids_in: np.ndarray  # (N,3) diffusion output
    dims: np.ndarray  # (N,3)
    centroids_out: np.ndarray  # (N,3) projected, -1 for unplaced
    placed: np.ndarray  # (N,) bool
    steps: list = field(default_factory=list)
    stop_reason: str = "all placed"


def trace_ems_projection(centroids, dims) -> Trace:
    c_in = np.asarray(centroids, dtype=np.float32)
    d = np.asarray(dims, dtype=np.float32)
    n = c_in.shape[0]
    out = np.zeros_like(c_in)
    placed = np.zeros(n, dtype=bool)
    trace = Trace(c_in.copy(), d.copy(), out, placed)

    # EMS list, kept in creation order exactly like the reference (delete chosen, append children).
    ems = [(0, np.zeros(3, np.float32), np.ones(3, np.float32))]
    next_id = 1
    pmins: list = []
    pmaxs: list = []
    to_place = list(range(n))

    def give_up(reason):
        trace.stop_reason = reason
        out[to_place] = -1.0

    step_no = 0
    while to_place:
        if not ems:
            give_up("no free space left")
            break
        idx = np.array(to_place)
        dd, cc = d[idx], c_in[idx]  # (T,3)
        emin = np.stack([e[1] for e in ems])  # (E,3)
        emax = np.stack([e[2] for e in ems])
        T, E = len(idx), len(ems)

        fit = ((emax - emin)[None] + FIT_TOL >= dd[:, None]).all(-1)  # (T,E)
        low = np.broadcast_to(emin[None], (T, E, 3))
        high = emax[None] - dd[:, None]  # (T,E,3)
        min_c = np.where(CORNER_SEL[None, None], high[:, :, None], low[:, :, None])  # (T,E,8,3)
        max_c = min_c + dd[:, None, None]
        cent_c = (min_c + max_c) / np.float32(2)
        inside = (min_c >= INSIDE_LO).all(-1) & (max_c <= INSIDE_HI).all(-1)
        if pmins:
            pmn, pmx = np.stack(pmins), np.stack(pmaxs)  # (P,3)
            ov = ((min_c[..., None, :] < pmx - OVERLAP_EPS) & (max_c[..., None, :] > pmn + OVERLAP_EPS)).all(-1)
            overlap = ov.any(-1)
        else:
            overlap = np.zeros((T, E, 8), dtype=bool)
        feasible = fit[:, :, None] & inside & ~overlap
        if not feasible.any():
            give_up("no feasible candidate for the remaining items")
            break

        # torch's norm (not numpy's): candidates tie at the ULP level on grid-aligned dims, and
        # the winner must be picked with the *reference's* arithmetic, or ties resolve differently.
        diffs = np.ascontiguousarray(cc[:, None, None] - cent_c)
        dist = torch.linalg.norm(torch.from_numpy(diffs), dim=3).numpy()
        flat = np.where(feasible, dist, np.float32(1e9)).reshape(-1)
        best = int(np.argmin(flat))  # first index on ties == reference
        t, rem = divmod(best, E * 8)
        e, k = divmod(rem, 8)
        item = to_place[t]
        ems_id, e_min, e_max = ems[e]
        b_min, b_max, b_cent = min_c[t, e, k], max_c[t, e, k], cent_c[t, e, k]

        before = [(i, mn.copy(), mx.copy()) for i, mn, mx in ems]
        out[item] = b_cent
        placed[item] = True
        pmins.append(b_min.copy())
        pmaxs.append(b_max.copy())
        to_place.pop(t)
        del ems[e]
        for axis in range(3):
            if b_min[axis] > e_min[axis] + SPLIT_GAP:
                nmin, nmax = e_min.copy(), e_max.copy()
                nmax[axis] = b_min[axis]
                if np.all(nmax - nmin > SPLIT_MIN):
                    ems.append((next_id, nmin, nmax))
                    next_id += 1
            if b_max[axis] < e_max[axis] - SPLIT_GAP:
                nmin, nmax = e_min.copy(), e_max.copy()
                nmin[axis] = b_max[axis]
                if np.all(nmax - nmin > SPLIT_MIN):
                    ems.append((next_id, nmin, nmax))
                    next_id += 1

        trace.steps.append(
            Step(
                index=step_no,
                item=item,
                ems_id=ems_id,
                corner=k,
                box_min=b_min.copy(),
                box_max=b_max.copy(),
                centroid=b_cent.copy(),
                predicted=c_in[item].copy(),
                distance=float(flat[best]),
                n_candidates=int(feasible.sum()),
                ems_before=before,
                ems_after=[(i, mn.copy(), mx.copy()) for i, mn, mx in ems],
                chosen_ems=(ems_id, e_min.copy(), e_max.copy()),
            )
        )
        step_no += 1
    return trace
