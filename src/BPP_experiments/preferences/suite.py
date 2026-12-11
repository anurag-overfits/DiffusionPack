"""
Preference test suite.

400 instances per object count (5 / 16 / 32), composed as
    Placement 150 | Grouping 50 | Ordering 50 | Proximity 50 | Separation 50 | Mixed 50
Each instance is a packing problem (item dimensions from the CSD test sets) plus one
natural-language command and its ground-truth rule(s).  The same instance is evaluated
as a hard preference (inpainting) and as a soft preference (guidance).

The suite is fully determined by (n_objects, seed).
"""
from __future__ import annotations

import glob
import os
import pickle
from typing import List

import numpy as np

from BPP_experiments.config import index_to_color

# (category, family, count) for 400 instances
COMPOSITION = [
    ("Placement", "ground", 25), ("Placement", "wall", 25), ("Placement", "corner", 25),
    ("Placement", "exact_pose", 25), ("Placement", "region", 25), ("Placement", "height_cap", 25),
    ("Grouping", "all_on_floor", 25), ("Grouping", "k_on_floor", 25),
    ("Ordering", "on_top", 25), ("Ordering", "chain3", 25),
    ("Proximity", "side_by_side_x", 13), ("Proximity", "side_by_side_y", 12),
    ("Proximity", "same_level", 25),
    ("Separation", "keep_clear", 50),
    ("Mixed", "mixed2", 25), ("Mixed", "mixed3", 25),
]

TEMPLATES = {
    "ground": [
        "place the {a} box on the ground",
        "the {a} box must sit on the floor",
        "keep the {a} box at floor level",
        "the {a} box has to rest directly on the floor of the bin",
        "put the {a} box at the very bottom, touching the ground",
    ],
    "wall": [
        "the {a} box must touch the {side} wall",
        "push the {a} box against the {side} wall",
        "keep the {a} box flush with the {side} wall of the bin",
        "the {a} box should be placed touching the {side} wall",
    ],
    "corner": [
        "place the {a} box in the {sx}-{sy} corner of the floor",
        "the {a} box goes in the {sx} {sy} floor corner",
        "put the {a} box on the floor, in the corner formed by the {sx} wall and the {sy} wall",
        "tuck the {a} box into the {sx}-{sy} bottom corner of the bin",
    ],
    "exact_pose": [
        "place the centre of the {a} box exactly at x={x}, y={y}, z={z}",
        "the {a} box must have its centroid at ({x}, {y}, {z})",
        "fix the {a} box so that its centre is at position ({x}, {y}, {z})",
        "put the {a} box with its centre at coordinates x={x}, y={y}, z={z}",
    ],
    "region": [
        "the {a} box must lie entirely in the {side} half of the bin",
        "keep the {a} box completely inside the {side} half of the container",
        "the whole {a} box should stay within the {side} half",
        "place the {a} box so that no part of it leaves the {side} half of the bin",
    ],
    "height_cap": [
        "the {a} box's top must not exceed height {cap}",
        "keep the top face of the {a} box at or below z={cap}",
        "the {a} box must not reach higher than {cap}",
        "the top of the {a} box has to stay under a height of {cap}",
    ],
    "all_on_floor": [
        "the following boxes must be on the ground: {items}",
        "place all of these boxes on the floor: {items}",
        "each of the boxes {items} has to rest on the ground",
        "keep the boxes {items} at floor level",
    ],
    "k_on_floor": [
        "at least {k} of the following boxes must be on the ground: {items}",
        "out of the boxes {items}, at least {k} have to rest on the floor",
        "make sure that {k} or more of these boxes sit on the ground: {items}",
        "among {items}, a minimum of {k} boxes must be placed on the floor",
    ],
    "on_top": [
        "place the {a} box directly on top of the {b} box",
        "the {a} box must rest directly on the {b} box",
        "stack the {a} box right on top of the {b} box",
        "put the {a} box immediately above the {b} box, resting on it",
        "the {b} box should carry the {a} box directly on top of it",
    ],
    "chain3": [
        "build a column: {c} at the bottom, {b} in the middle, {a} on top",
        "stack three boxes: the {b} box directly on the {c} box, and the {a} box directly on the {b} box",
        "{b} directly on {c}, {a} directly on {b}",
        "make a tower with the {c} box at the base, the {b} box on it and the {a} box on top of that",
    ],
    "side_by_side": [
        "the {a} box must be immediately {rel} the {b} box",
        "place the {a} box directly {rel} the {b} box, touching it",
        "put the {a} box right {rel} the {b} box so that they touch side by side",
        "the {a} box should sit side by side with the {b} box, immediately {rel} it",
    ],
    "same_level": [
        "the {a} box must rest at the same height as the {b} box",
        "the {a} box and the {b} box must have their bottoms at the same level",
        "keep the bottom of the {a} box level with the bottom of the {b} box",
        "the {a} box should stand on the same level as the {b} box",
    ],
    "keep_clear": [
        "the {a} box must be kept clear of the {b} box, at least {dist} {rel2}",
        "keep a gap of at least {dist} between the {a} box and the {b} box, with {a} {rel2}",
        "the {a} box has to stay at least {dist} away from the {b} box, {rel2}",
        "leave a clearance of {dist} or more: the {a} box {rel2} of the {b} box",
    ],
}
_REL = {"left": "to the left of", "right": "to the right of", "front": "in front of", "behind": "behind"}
_REL2 = {"left": "to its left", "right": "to its right", "front": "in front of it", "behind": "behind it"}
_OPP = {"left": "right", "right": "left", "front": "back", "behind": "front"}


def _name(i):
    return index_to_color[int(i)]


def _fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _atomic(family: str, dims: np.ndarray, rng, avoid=()):
    """Sample one family on items not in `avoid`. Returns (rules, text, items) or None."""
    N = dims.shape[0]
    free = [i for i in range(N) if i not in avoid]
    pick = lambda k: [int(i) for i in rng.choice(free, size=k, replace=False)]
    tpl = lambda fam: TEMPLATES[fam][int(rng.integers(len(TEMPLATES[fam])))]
    need = {"on_top": 2, "chain3": 3, "side_by_side_x": 2, "side_by_side_y": 2, "same_level": 2,
            "keep_clear": 2, "all_on_floor": 2 if N <= 5 else 3, "k_on_floor": 3}.get(family, 1)
    if len(free) < need:
        return None
    for _ in range(200):
        if family == "ground":
            (a,) = pick(1)
            return [{"type": "ground", "a": a}], tpl("ground").format(a=_name(a)), [a]
        if family == "wall":
            (a,) = pick(1)
            side = str(rng.choice(["left", "right", "front", "back"]))
            return [{"type": "wall", "a": a, "side": side}], tpl("wall").format(a=_name(a), side=side), [a]
        if family == "corner":
            (a,) = pick(1)
            sx, sy = str(rng.choice(["left", "right"])), str(rng.choice(["front", "back"]))
            return ([{"type": "corner", "a": a, "sx": sx, "sy": sy}],
                    tpl("corner").format(a=_name(a), sx=sx, sy=sy), [a])
        if family == "exact_pose":
            (a,) = pick(1)
            w, l, h = dims[a]
            x = round(float(rng.integers(0, round((1 - w) / 0.05) + 1)) * 0.05 + w / 2, 3)
            y = round(float(rng.integers(0, round((1 - l) / 0.05) + 1)) * 0.05 + l / 2, 3)
            z = round(float(h / 2), 3)
            return ([{"type": "pose", "a": a, "xyz": [x, y, z]}],
                    tpl("exact_pose").format(a=_name(a), x=_fmt(x), y=_fmt(y), z=_fmt(z)), [a])
        if family == "region":
            (a,) = pick(1)
            side = str(rng.choice(["left", "right", "front", "back"]))
            if dims[a, 0 if side in ("left", "right") else 1] > 0.5:
                continue
            return [{"type": "region", "a": a, "side": side}], tpl("region").format(a=_name(a), side=side), [a]
        if family == "height_cap":
            (a,) = pick(1)
            caps = [c for c in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8) if c >= dims[a, 2] - 1e-9]
            if not caps:
                continue
            cap = float(rng.choice(caps))
            return ([{"type": "height_cap", "a": a, "cap": cap}],
                    tpl("height_cap").format(a=_name(a), cap=_fmt(cap)), [a])
        if family in ("all_on_floor", "k_on_floor"):
            hi = min(6, len(free))
            lo = 2 if N <= 5 else 3
            size = int(rng.integers(lo, hi + 1)) if family == "all_on_floor" else int(rng.integers(3, hi + 1))
            items = pick(size)
            names = ", ".join(_name(i) for i in items)
            if family == "all_on_floor":
                if (dims[items, 0] * dims[items, 1]).sum() > 1.0:
                    continue
                return ([{"type": "ground", "a": i} for i in items],
                        tpl("all_on_floor").format(items=names), items)
            k = int(rng.integers(2, size))
            return ([{"type": "k_on_floor", "items": items, "k": k}],
                    tpl("k_on_floor").format(items=names, k=k), items)
        if family == "on_top":
            a, b = pick(2)
            if dims[a, 2] + dims[b, 2] > 1 + 1e-9:
                continue
            return ([{"type": "on_top", "a": a, "b": b}],
                    tpl("on_top").format(a=_name(a), b=_name(b)), [a, b])
        if family == "chain3":
            a, b, c = pick(3)
            if dims[[a, b, c], 2].sum() > 1 + 1e-9:
                continue
            return ([{"type": "on_top", "a": b, "b": c}, {"type": "on_top", "a": a, "b": b}],
                    tpl("chain3").format(a=_name(a), b=_name(b), c=_name(c)), [a, b, c])
        if family in ("side_by_side_x", "side_by_side_y"):
            a, b = pick(2)
            d = str(rng.choice(["left", "right"] if family.endswith("x") else ["front", "behind"]))
            ax = 0 if family.endswith("x") else 1
            if dims[a, ax] + dims[b, ax] > 1 + 1e-9:
                continue
            return ([{"type": "beside", "a": a, "b": b, "dir": d}],
                    tpl("side_by_side").format(a=_name(a), b=_name(b), rel=_REL[d]), [a, b])
        if family == "same_level":
            a, b = pick(2)
            if min(dims[a, 0] + dims[b, 0], dims[a, 1] + dims[b, 1]) > 1 + 1e-9:
                continue  # the two footprints cannot share one level
            return ([{"type": "same_level", "a": a, "b": b}],
                    tpl("same_level").format(a=_name(a), b=_name(b)), [a, b])
        if family == "keep_clear":
            a, b = pick(2)
            d = str(rng.choice(["left", "right", "front", "behind"]))
            ax = 0 if d in ("left", "right") else 1
            dist = float(rng.choice([0.1, 0.15, 0.2]))
            if dims[a, ax] + dims[b, ax] + dist > 1 + 1e-9:
                continue
            return ([{"type": "clear", "a": a, "b": b, "dir": d, "dist": dist}],
                    tpl("keep_clear").format(a=_name(a), b=_name(b), dist=_fmt(dist), rel2=_REL2[d]), [a, b])
        raise ValueError(family)
    return None


_MIX_POOL = ["ground", "wall", "corner", "region", "height_cap", "on_top",
             "side_by_side_x", "side_by_side_y", "same_level", "keep_clear"]


def _mixed(k: int, dims, rng):
    rules, texts, used = [], [], []
    fams = [str(f) for f in rng.choice(_MIX_POOL, size=k, replace=False)]
    for fam in fams:
        got = _atomic(fam, dims, rng, avoid=used)
        if got is None:
            return None
        r, t, items = got
        rules += r
        texts.append(t)
        used += items
    return rules, ", and ".join(texts), used, fams


def load_instances(bench_dir: str, n_objects: int, n: int) -> List[np.ndarray]:
    """Item dimensions for the suite, from the CSD test sets (all five seed files): the
    `n` instances with the most items (16-item files for the 5- and 16-object suites,
    32-item files for the 32-object suite).  The 5-object suite keeps the first five
    items in bottom-up order, i.e. the kind of prefix the model was trained on."""
    prefix = "BM32" if n_objects == 32 else "BM16"
    pool = []
    for path in sorted(glob.glob(os.path.join(bench_dir, f"{prefix}_seed*.pickle"))):
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        pool += [np.asarray(x, dtype=np.float64) for x in (data["data"] if isinstance(data, dict) else data)]
    pool.sort(key=lambda x: -x.shape[0])  # stable: keeps file order among equal sizes
    if len(pool) < n:
        raise RuntimeError(f"only {len(pool)} instances found in {bench_dir}")
    out = []
    for item in pool[:n]:
        if n_objects == 5:
            bottom = item[:, 0, 2] - item[:, 1, 2] / 2
            dist = np.linalg.norm(item[:, 0, :2], axis=1)
            item = item[np.lexsort((dist, bottom))][:5]
        out.append(np.round(item[:, 1, :], 6))
    return out


def build_suite(bench_dir: str, n_objects: int, seed: int = 0, scale: float = 1.0) -> List[dict]:
    """Returns a list of instance dicts: id, n_objects, dims, category, family, rules,
    command, n_rules.  `scale` < 1 shrinks every family proportionally (smoke tests)."""
    rng = np.random.default_rng(1000 * n_objects + seed)
    comp = [(c, f, max(1, int(round(k * scale)))) for c, f, k in COMPOSITION]
    total = sum(k for _, _, k in comp)
    spare = total // 2  # instances on which a family cannot be posed are skipped
    all_dims = load_instances(bench_dir, n_objects, total + spare)
    suite, idx, cursor = [], 0, 0
    for category, family, count in comp:
        for _ in range(count):
            while True:
                if cursor >= len(all_dims):
                    raise RuntimeError(f"ran out of instances while sampling {family}")
                dims = all_dims[cursor]
                cursor += 1
                got = None
                for _try in range(20):
                    got = (_mixed(int(family[-1]), dims, rng) if family.startswith("mixed")
                           else _atomic(family, dims, rng))
                    if got is not None:
                        break
                if got is not None:
                    break
            if family.startswith("mixed"):
                rules, text, items, fams = got
            else:
                rules, text, items = got
                fams = [family]
            n_rules = sum(r["k"] if r["type"] == "k_on_floor" else 1 for r in rules)
            suite.append({
                "id": f"n{n_objects}-{idx:03d}", "n_objects": n_objects, "dims": dims.tolist(),
                "category": category, "family": family, "sub_families": fams, "rules": rules,
                "command": text, "n_rules": n_rules, "items": [int(i) for i in items],
            })
            idx += 1
    return suite
