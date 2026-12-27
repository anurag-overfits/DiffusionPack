"""
Parity harness for EMS projection implementations.

``corpus(...)`` yields the instances a faster implementation must reproduce *exactly*
(``torch.equal`` on centroids and placed masks) against ``ProjectionsThroughEMS``.  It deliberately
includes the hard cases: grid-aligned dims where candidates tie at the ULP level (these make a
numpy norm and torch's norm pick different winners ~3 % of the time), unplaceable items, and
mixed N (padding).
"""
from __future__ import annotations

import torch


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def make_batch(kind: str, n: int, rows: int, seed: int):
    """Return (centroids (rows,n,3), dims (rows,n,3)); every row is an independent instance."""
    g = _gen(seed)
    if kind == "grid":  # dims on a 0.1 grid  -> many exact / ULP-level ties
        dims = torch.randint(1, 5, (rows, n, 3), generator=g).float() / 10.0
    elif kind == "rsd":  # paper's RSD: integers in [1,5] / 10 (same grid, wider range)
        dims = torch.randint(1, 6, (rows, n, 3), generator=g).float() / 10.0
    elif kind == "continuous":  # no ties
        dims = 0.1 + 0.4 * torch.rand((rows, n, 3), generator=g)
    elif kind == "overfull":  # total volume > container: forces unplaced items (-1 outputs)
        dims = 0.3 + 0.3 * torch.rand((rows, n, 3), generator=g)
    else:
        raise ValueError(kind)
    cents = torch.rand((rows, n, 3), generator=g)
    return cents, dims


KINDS = ("grid", "rsd", "continuous", "overfull")


def run_reference(cents, dims):
    from BPP_experiments.inference.projections import ProjectionsThroughEMS

    return ProjectionsThroughEMS().project_cuboids_2(cents.clone(), dims.clone(), {})


def assert_exact(ref, got, tag=""):
    """Bit-exact comparison; reports the first differing row on failure."""
    rc, rm = ref
    gc, gm = got
    gc, gm = gc.cpu(), gm.cpu()
    if not torch.equal(rm, gm):
        bad = (rm != gm).any(1).nonzero().flatten().tolist()
        raise AssertionError(f"{tag}: placed-mask mismatch in rows {bad[:10]} ({len(bad)} total)")
    if not torch.equal(rc, gc):
        bad = (rc != gc).any(-1).any(-1).nonzero().flatten().tolist()
        worst = (rc - gc).abs().max().item()
        raise AssertionError(f"{tag}: centroid mismatch in {len(bad)} rows (e.g. {bad[:10]}), max |diff|={worst:.3g}")
