"""
Preference rule library.

Every atomic rule is a small dict (picklable / JSON-able).  From a list of atomic rules a
``RuleSpec`` derives the three objects the pipeline needs:

    build()  -> f(centroids, dims)        inpainting rule (hard preference, Eq. 2)
    cost()   -> c(centroids, dims) (B,)   differentiable cost (soft preference, Eqs. 3-4)
    check()  -> (B,) bool                 binary pass / fail predicate used for SR

Conventions (unit container, same as the LLM prompts): x = left(0) -> right(1),
y = front(0) -> back(1), z = floor(0) -> top(1).  Centroids / dims are (B,N,3) tensors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

TOL = 0.01  # pass/fail tolerance (1 % of the container edge)
POSE_TOL = 0.05  # "exact pose" is judged to half a 0.1 grid cell

_AXIS = {"left": (0, -1), "right": (0, +1), "front": (1, -1), "behind": (1, +1)}
_WALL = {"left": (0, 0), "right": (0, 1), "front": (1, 0), "back": (1, 1)}


def _half(d, i, a):
    return d[:, i, a] / 2


def _clamp_inside(v, half):
    return torch.minimum(torch.maximum(v, half), 1 - half)


# --------------------------------------------------------------------------- #
# inpainting: apply one atomic rule to a (cloned) centroid tensor, in place
# --------------------------------------------------------------------------- #
def _set(c: torch.Tensor, a, ax, value) -> torch.Tensor:
    """Out-of-place c[:, a, ax] = value (keeps the autograd graph of the soft cost valid)."""
    c = c.clone()
    c[:, a, ax] = value
    return c


def _apply(rule: dict, c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    t = rule["type"]
    if t == "ground":
        a = rule["a"]
        c = _set(c, a, 2, _half(d, a, 2))
    elif t == "wall":
        a = rule["a"]
        ax, side = _WALL[rule["side"]]
        c = _set(c, a, ax, _half(d, a, ax) if side == 0 else 1 - _half(d, a, ax))
    elif t == "corner":
        a = rule["a"]
        for wall in (rule["sx"], rule["sy"]):
            ax, side = _WALL[wall]
            c = _set(c, a, ax, _half(d, a, ax) if side == 0 else 1 - _half(d, a, ax))
        c = _set(c, a, 2, _half(d, a, 2))
    elif t == "pose":
        a = rule["a"]
        c = _set(c, a, slice(None), torch.tensor(rule["xyz"], dtype=c.dtype, device=c.device))
    elif t == "region":
        a = rule["a"]
        ax, side = _WALL[rule["side"]]
        h = _half(d, a, ax)
        if side == 0:  # stay in the low half: max face <= 0.5
            c = _set(c, a, ax, torch.minimum(c[:, a, ax], 0.5 - h))
        else:
            c = _set(c, a, ax, torch.maximum(c[:, a, ax], 0.5 + h))
    elif t == "height_cap":
        a = rule["a"]
        c = _set(c, a, 2, torch.minimum(c[:, a, 2], rule["cap"] - _half(d, a, 2)))
    elif t == "on_top":
        a, b = rule["a"], rule["b"]
        c = _set(c, a, 2, c[:, b, 2] + _half(d, b, 2) + _half(d, a, 2))
        for ax in (0, 1):
            c = _set(c, a, ax, _clamp_inside(c[:, b, ax], _half(d, a, ax)))
    elif t == "beside":
        a, b = rule["a"], rule["b"]
        ax, sign = _AXIS[rule["dir"]]
        other = 1 - ax
        c = _set(c, a, ax, c[:, b, ax] + sign * (_half(d, b, ax) + _half(d, a, ax)))
        c = _set(c, a, other, _clamp_inside(c[:, b, other], _half(d, a, other)))
        c = _set(c, a, 2, c[:, b, 2] - _half(d, b, 2) + _half(d, a, 2))
    elif t == "same_level":
        a, b = rule["a"], rule["b"]
        c = _set(c, a, 2, c[:, b, 2] - _half(d, b, 2) + _half(d, a, 2))
    elif t == "clear":
        a, b = rule["a"], rule["b"]
        ax, sign = _AXIS[rule["dir"]]
        bound = c[:, b, ax] + sign * (_half(d, b, ax) + rule["dist"] + _half(d, a, ax))
        c = _set(c, a, ax, torch.maximum(c[:, a, ax], bound) if sign > 0 else torch.minimum(c[:, a, ax], bound))
    elif t == "k_on_floor":
        items = torch.tensor(rule["items"], device=c.device)
        bottom = c[:, items, 2] - d[:, items, 2] / 2  # (B,S)
        low = bottom.topk(rule["k"], dim=1, largest=False).indices  # (B,k)
        chosen = items[low]
        rows = torch.arange(c.shape[0], device=c.device)[:, None].expand_as(chosen)
        c = c.clone()
        c[rows, chosen, 2] = d[rows, chosen, 2] / 2
    else:
        raise ValueError(f"unknown rule type {t!r}")
    return c


# --------------------------------------------------------------------------- #
# predicates
# --------------------------------------------------------------------------- #
def _overlap_len(c, d, a, b, ax):
    lo = torch.maximum(c[:, a, ax] - _half(d, a, ax), c[:, b, ax] - _half(d, b, ax))
    hi = torch.minimum(c[:, a, ax] + _half(d, a, ax), c[:, b, ax] + _half(d, b, ax))
    return (hi - lo).clamp(min=0)


def _on_ground(c, d, a):
    return (c[:, a, 2] - _half(d, a, 2)).abs() <= TOL


def _check(rule: dict, c, d, placed) -> torch.Tensor:
    t = rule["type"]
    if t == "k_on_floor":
        items = rule["items"]
        on = torch.stack([_on_ground(c, d, i) & placed[:, i] for i in items], dim=1)
        return on.sum(dim=1) >= rule["k"]
    a = rule["a"]
    ok = placed[:, a].clone()
    if "b" in rule:
        ok &= placed[:, rule["b"]]
    if t == "ground":
        ok &= _on_ground(c, d, a)
    elif t == "wall":
        ax, side = _WALL[rule["side"]]
        face = c[:, a, ax] - _half(d, a, ax) if side == 0 else c[:, a, ax] + _half(d, a, ax)
        ok &= (face - side).abs() <= TOL
    elif t == "corner":
        for wall in (rule["sx"], rule["sy"]):
            ax, side = _WALL[wall]
            face = c[:, a, ax] - _half(d, a, ax) if side == 0 else c[:, a, ax] + _half(d, a, ax)
            ok &= (face - side).abs() <= TOL
        ok &= _on_ground(c, d, a)
    elif t == "pose":
        tgt = torch.tensor(rule["xyz"], dtype=c.dtype, device=c.device)
        ok &= ((c[:, a, :] - tgt).abs() <= POSE_TOL).all(dim=-1)
    elif t == "region":
        ax, side = _WALL[rule["side"]]
        if side == 0:
            ok &= c[:, a, ax] + _half(d, a, ax) <= 0.5 + TOL
        else:
            ok &= c[:, a, ax] - _half(d, a, ax) >= 0.5 - TOL
    elif t == "height_cap":
        ok &= c[:, a, 2] + _half(d, a, 2) <= rule["cap"] + TOL
    elif t == "on_top":
        b = rule["b"]
        gap = (c[:, a, 2] - _half(d, a, 2)) - (c[:, b, 2] + _half(d, b, 2))
        area = _overlap_len(c, d, a, b, 0) * _overlap_len(c, d, a, b, 1)
        # at least half of the largest footprint overlap the two cuboids can have
        best = torch.minimum(d[:, a, 0], d[:, b, 0]) * torch.minimum(d[:, a, 1], d[:, b, 1])
        ok &= (gap.abs() <= TOL) & (area >= 0.5 * best)
    elif t == "beside":
        b = rule["b"]
        ax, sign = _AXIS[rule["dir"]]
        other = 1 - ax
        gap = sign * (c[:, a, ax] - c[:, b, ax]) - (_half(d, a, ax) + _half(d, b, ax))
        ok &= gap.abs() <= TOL
        ok &= (_overlap_len(c, d, a, b, other) > TOL) & (_overlap_len(c, d, a, b, 2) > TOL)
    elif t == "same_level":
        b = rule["b"]
        ok &= ((c[:, a, 2] - _half(d, a, 2)) - (c[:, b, 2] - _half(d, b, 2))).abs() <= TOL
    elif t == "clear":
        b = rule["b"]
        ax, sign = _AXIS[rule["dir"]]
        gap = sign * (c[:, a, ax] - c[:, b, ax]) - (_half(d, a, ax) + _half(d, b, ax))
        ok &= gap >= rule["dist"] - TOL
    else:
        raise ValueError(f"unknown rule type {t!r}")
    return ok


@dataclass
class RuleSpec:
    """A conjunction of atomic rules. Picklable, so it can be shipped to worker processes."""

    rules: List[dict]

    def build(self):
        rules = self.rules

        def f(centroids: torch.Tensor, dims: torch.Tensor) -> torch.Tensor:
            c = centroids
            for r in rules:
                c = _apply(r, c, dims)
            return c if c is not centroids else centroids.clone()

        return f

    def cost(self):
        """Soft version: squared distance to the rule's fixed point, zero iff satisfied.
        The target is differentiable w.r.t. the cuboids it reads, so relational rules
        ("A on B") push both A and B."""
        f = self.build()

        def cost_fn(centroids: torch.Tensor, dims: torch.Tensor) -> torch.Tensor:
            target = f(f(centroids, dims), dims)
            return ((centroids - target) ** 2).sum(dim=(1, 2))

        return cost_fn

    def check(self, centroids: torch.Tensor, dims: torch.Tensor, placed: torch.Tensor) -> torch.Tensor:
        ok = torch.ones(centroids.shape[0], dtype=torch.bool, device=centroids.device)
        placed = placed.bool()
        for r in self.rules:
            ok &= _check(r, centroids, dims, placed)
        return ok

    def items(self) -> set:
        out = set()
        for r in self.rules:
            out.update(r.get("items", []))
            for k in ("a", "b"):
                if k in r:
                    out.add(r[k])
        return out
