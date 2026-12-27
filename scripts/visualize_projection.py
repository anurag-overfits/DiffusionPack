#!/usr/bin/env python
"""
Visualise how the keypoint (EMS) projection turns a diffusion output into a feasible packing.

Outputs (all deterministic for a given --seed):
  <out>/projection.html   self-contained interactive 3D player: slider / play button, orbit & zoom.
                          Shows the pieces, the free spaces (EMS), the space and corner chosen at
                          each step, and the arrow from the diffusion prediction to its final spot.
  <out>/projection.pdf    vector figure for the paper (small multiples of selected steps)
  <out>/projection.svg / .png   same figure, other formats

Input: a generated instance (stand-in for diffusion output: uniform centroids) or real model
output via ``--npz file.npz`` with arrays ``centroids`` (N,3) and ``dims`` (N,3), unit container.

Examples
  python scripts/visualize_projection.py --source rsd --n 16 --seed 3
  python scripts/visualize_projection.py --npz sample.npz --theme dark --offline
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from BPP_experiments.inference.ems_trace import Trace, trace_ems_projection  # noqa: E402

# --------------------------------------------------------------------------- geometry
_V = np.array(list(itertools.product((0, 1), repeat=3)))  # vertex index = 4*ix + 2*iy + iz
_TRIS = np.array(
    [(0, 4, 6), (0, 6, 2), (1, 5, 7), (1, 7, 3), (0, 2, 3), (0, 3, 1),
     (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 6, 7), (2, 7, 3)]
)  # fmt: skip
_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def _verts(bmin, bmax):
    return bmin + _V * (bmax - bmin)  # (8,3)


def _edge_xyz(boxes):
    """Line coordinates (with None separators) for the 12 edges of each (min, max) box."""
    xs, ys, zs = [], [], []
    for bmin, bmax in boxes:
        v = _verts(np.asarray(bmin, float), np.asarray(bmax, float))
        for a, b in _EDGES:
            xs += [v[a, 0], v[b, 0], None]
            ys += [v[a, 1], v[b, 1], None]
            zs += [v[a, 2], v[b, 2], None]
    return xs, ys, zs


# --------------------------------------------------------------------------- style
def _palette(n):
    import matplotlib

    cols = []
    for name in ("tab20", "tab20b", "tab20c"):
        cmap = matplotlib.colormaps[name]
        cols += [matplotlib.colors.to_hex(cmap(i)) for i in range(20)]
    return [cols[i % len(cols)] for i in range(n)]


THEMES = {
    "light": dict(bg="#ffffff", fg="#1a1a1a", grid="#d8d8d8", edge="#222222", ems="#2a7de1", pick="#e8590c", muted="#8a8a8a"),
    "dark": dict(bg="#0f1115", fg="#ececec", grid="#2b2f36", edge="#f2f2f2", ems="#5aa9ff", pick="#ffa94d", muted="#8b93a1"),
}


# --------------------------------------------------------------------------- interactive HTML
def build_html(tr: Trace, path: str, theme: str = "light", offline: bool = False, title: str = "") -> None:
    import plotly.graph_objects as go

    T = THEMES[theme]
    n = len(tr.dims)
    colors = _palette(n)
    pred_min = tr.centroids_in - tr.dims / 2
    pred_max = tr.centroids_in + tr.dims / 2

    def mesh_for(items):
        xs, ys, zs, I, J, K, fc = [], [], [], [], [], [], []
        for it in items:
            s = next(s for s in tr.steps if s.item == it)
            v = _verts(s.box_min, s.box_max)
            base = len(xs)
            xs += v[:, 0].tolist(); ys += v[:, 1].tolist(); zs += v[:, 2].tolist()
            I += (_TRIS[:, 0] + base).tolist(); J += (_TRIS[:, 1] + base).tolist(); K += (_TRIS[:, 2] + base).tolist()
            fc += [colors[it]] * len(_TRIS)
        return dict(x=xs, y=ys, z=zs, i=I, j=J, k=K, facecolor=fc)

    def frame_data(si):
        """si = 0: raw diffusion output. si >= 1: after placement step si-1."""
        placed_items = [s.item for s in tr.steps[:si]]
        cur = tr.steps[si - 1] if si >= 1 else None
        mesh = mesh_for(placed_items)
        ex, ey, ez = _edge_xyz([(s.box_min, s.box_max) for s in tr.steps[:si]])
        if cur is None:
            free = [(np.zeros(3), np.ones(3))]
            pred_items = list(range(n))
        else:
            free = [(mn, mx) for _, mn, mx in cur.ems_after]
            pred_items = [cur.item]
        fx, fy, fz = _edge_xyz(free)
        if cur is not None:
            cx, cy, cz = _edge_xyz([(cur.box_min, cur.box_max)])
            sx, sy, sz = _edge_xyz([(cur.chosen_ems[1], cur.chosen_ems[2])])
            ax = [cur.predicted[0], cur.centroid[0]]
            ay = [cur.predicted[1], cur.centroid[1]]
            az = [cur.predicted[2], cur.centroid[2]]
        else:
            cx = cy = cz = sx = sy = sz = ax = ay = az = []
        gx, gy, gz = _edge_xyz([(pred_min[i], pred_max[i]) for i in pred_items])
        return [
            go.Mesh3d(**mesh),
            go.Scatter3d(x=ex, y=ey, z=ez),
            go.Scatter3d(x=fx, y=fy, z=fz),
            go.Scatter3d(x=sx, y=sy, z=sz),
            go.Scatter3d(x=cx, y=cy, z=cz),
            go.Scatter3d(x=gx, y=gy, z=gz),
            go.Scatter3d(x=ax, y=ay, z=az),
        ]

    def caption(si):
        if si == 0:
            return ("<b>Diffusion output</b> (before projection)<br>"
                    f"{n} cuboids, centroids predicted jointly; boxes may overlap or leave the container")
        s = tr.steps[si - 1]
        corner = "(" + ", ".join(f"{a}:{'hi' if (s.corner >> (2 - i)) & 1 else 'lo'}" for i, a in enumerate("xyz")) + ")"
        txt = (f"<b>Step {si}/{len(tr.steps)}</b>: place item {s.item}<br>"
               f"free space #{s.ems_id}, corner {corner}<br>"
               f"moved {s.distance:.3f} from prediction · {s.n_candidates} feasible candidates")
        if si == len(tr.steps):
            placed = int(tr.placed.sum())
            txt += f"<br><b>Done</b>: {placed}/{n} placed" + ("" if placed == n else f" ({tr.stop_reason})")
        return txt

    def ann(si):
        return [dict(text=caption(si), xref="paper", yref="paper", x=0.01, y=0.99, showarrow=False,
                     align="left", xanchor="left", yanchor="top", font=dict(size=13, color=T["fg"]))]

    legend = []
    for i in range(n):
        d = tr.dims[i]
        status = "" if tr.placed[i] else " ✗"
        legend.append(f"<span style='color:{colors[i]}'>■</span> {i}: {d[0]:.1f}×{d[1]:.1f}×{d[2]:.1f}{status}")
    half = (len(legend) + 1) // 2
    legend_ann = [
        dict(text="<b>Pieces</b> (L×W×H)<br>" + "<br>".join(legend[:half]), xref="paper", yref="paper", x=0.995,
             y=0.99, showarrow=False, align="left", xanchor="right", yanchor="top", font=dict(size=10, color=T["fg"])),
    ]
    if len(legend) > half:
        legend_ann.append(dict(text="<br>".join(legend[half:]), xref="paper", yref="paper", x=0.995, y=0.935,
                               showarrow=False, align="left", xanchor="right", yanchor="top",
                               font=dict(size=10, color=T["fg"])))
        legend_ann[0]["x"] = 0.89

    key = dict(mode="lines", hoverinfo="skip", showlegend=False)
    first = frame_data(0)
    first[0].update(opacity=1.0, flatshading=True, hoverinfo="skip", lighting=dict(ambient=0.7, diffuse=0.6, specular=0.05))
    first[1].update(**key, line=dict(color=T["edge"], width=2))
    first[2].update(**key, line=dict(color=T["ems"], width=2, dash="dot"))
    first[3].update(**key, line=dict(color=T["pick"], width=5))
    first[4].update(**key, line=dict(color=T["edge"], width=7))
    first[5].update(**key, line=dict(color=T["muted"], width=3, dash="dash"))
    first[6].update(mode="lines+markers", hoverinfo="skip", showlegend=False,
                    line=dict(color=T["pick"], width=6), marker=dict(size=[3, 6], color=T["pick"]))
    kx, ky, kz = _edge_xyz([(np.zeros(3), np.ones(3))])
    container = go.Scatter3d(x=kx, y=ky, z=kz,
                             mode="lines", line=dict(color=T["fg"], width=3), hoverinfo="skip", showlegend=False)

    n_frames = len(tr.steps) + 1
    frames = [go.Frame(data=frame_data(si), traces=[1, 2, 3, 4, 5, 6, 7], name=str(si),
                       layout=dict(annotations=ann(si) + legend_ann)) for si in range(n_frames)]
    fig = go.Figure(data=[container] + first, frames=frames)
    ax = dict(range=[0, 1], backgroundcolor=T["bg"], gridcolor=T["grid"], zerolinecolor=T["grid"],
              color=T["fg"], showspikes=False)
    fig.update_layout(
        title=dict(text=title or "DiffusionPack: keypoint (EMS) projection, step by step", font=dict(color=T["fg"], size=16)),
        paper_bgcolor=T["bg"], plot_bgcolor=T["bg"], height=760, margin=dict(l=0, r=0, t=50, b=0),
        scene=dict(xaxis=dict(title="x (L)", **ax), yaxis=dict(title="y (W)", **ax), zaxis=dict(title="z (H)", **ax),
                   aspectmode="cube", camera=dict(eye=dict(x=1.5, y=-1.6, z=1.0))),
        annotations=ann(0) + legend_ann,
        updatemenus=[dict(type="buttons", direction="left", x=0.01, y=0.02, xanchor="left", yanchor="bottom",
                          bgcolor=T["grid"], font=dict(color=T["fg"]),
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=900, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.12, len=0.86, y=0.02, currentvalue=dict(prefix="Step: ", font=dict(color=T["fg"])),
                      font=dict(color=T["fg"]), bgcolor=T["grid"],
                      steps=[dict(method="animate", label=("raw" if si == 0 else str(si)),
                                  args=[[str(si)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
                             for si in range(n_frames)])],
    )
    fig.write_html(path, include_plotlyjs=True if offline else "cdn", full_html=True, auto_play=False)


# --------------------------------------------------------------------------- paper figure
def build_figure(tr: Trace, out_prefix: str, theme: str = "light", n_panels: int = 6, ems: str = "chosen") -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    T = THEMES[theme]
    n = len(tr.dims)
    colors = _palette(n)
    n_steps = len(tr.steps)
    picks = sorted({int(round(x)) for x in np.linspace(1, n_steps, max(n_panels - 1, 1))}) if n_steps else []
    panels = [0] + picks  # 0 = raw diffusion output

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})
    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig = plt.figure(figsize=(2.3 * cols, 2.3 * rows + 0.2), facecolor=T["bg"])

    def faces(bmin, bmax):
        v = _verts(np.asarray(bmin, float), np.asarray(bmax, float))
        return [v[list(f)] for f in ((0, 4, 5, 1), (2, 6, 7, 3), (0, 2, 3, 1), (4, 6, 7, 5), (0, 4, 6, 2), (1, 5, 7, 3))]

    def edges(boxes):
        segs = []
        for bmin, bmax in boxes:
            v = _verts(np.asarray(bmin, float), np.asarray(bmax, float))
            segs += [(v[a], v[b]) for a, b in _EDGES]
        return segs

    for p, si in enumerate(panels):
        ax = fig.add_subplot(rows, cols, p + 1, projection="3d", facecolor=T["bg"])
        ax.add_collection3d(Line3DCollection(edges([(np.zeros(3), np.ones(3))]), colors=T["fg"], linewidths=0.8))
        if si == 0:  # raw diffusion output
            for i in range(n):
                ax.add_collection3d(Poly3DCollection(faces(tr.centroids_in[i] - tr.dims[i] / 2, tr.centroids_in[i] + tr.dims[i] / 2),
                                                     facecolor=colors[i], edgecolor=T["edge"], linewidths=0.3, alpha=0.45))
            label = "(a) diffusion output"
        else:
            for s in tr.steps[:si]:
                ax.add_collection3d(Poly3DCollection(faces(s.box_min, s.box_max), facecolor=colors[s.item],
                                                     edgecolor=T["edge"], linewidths=0.4, alpha=1.0))
            cur = tr.steps[si - 1]
            if ems == "all":  # every live free space after the split
                shown = [(mn, mx) for _, mn, mx in cur.ems_after]
            elif ems == "chosen":  # only the free space that was split at this step
                shown = [(cur.chosen_ems[1], cur.chosen_ems[2])]
            else:
                shown = []
            ax.add_collection3d(Line3DCollection(edges(shown), colors=T["ems"], linewidths=0.7, linestyles="--"))
            ax.add_collection3d(Line3DCollection(edges([(cur.box_min, cur.box_max)]), colors=T["pick"], linewidths=1.6))
            ax.plot(*zip(cur.predicted, cur.centroid), color=T["pick"], lw=1.0, marker="o", ms=2)
            tag = "final" if si == n_steps else f"step {si}"
            label = f"({chr(97 + p)}) {tag}: item {cur.item}"
        m = 0.12  # margin so raw diffusion boxes that stick out of the container are not clipped
        ax.set_xlim(-m, 1 + m); ax.set_ylim(-m, 1 + m); ax.set_zlim(-m, 1 + m)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=22, azim=-58)
        ax.set_axis_off()
        ax.set_title(label, color=T["fg"], fontsize=8, pad=-2)
    fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0.0, wspace=0, hspace=0.05)
    written = []
    for ext in ("pdf", "svg", "png"):
        f = f"{out_prefix}.{ext}"
        fig.savefig(f, dpi=300, facecolor=T["bg"], bbox_inches="tight")
        written.append(f)
    plt.close(fig)
    return written


# --------------------------------------------------------------------------- CLI
def load_instance(args):
    if args.npz:
        z = np.load(args.npz)
        return z["centroids"].astype(np.float32), z["dims"].astype(np.float32)
    from BPP_experiments.util import generate_CSD, generate_RSD

    dims = np.array(generate_CSD(args.n, args.seed) if args.source == "csd" else generate_RSD(args.n, args.seed), np.float32)
    rng = np.random.default_rng(args.seed)
    return rng.random((len(dims), 3), dtype=np.float32), dims  # stand-in for diffusion output


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["rsd", "csd"], default="rsd")
    ap.add_argument("--n", type=int, default=16, help="number of cuboids (CSD: number of divisions)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--npz", help="real model output: arrays 'centroids' (N,3) and 'dims' (N,3)")
    ap.add_argument("--theme", choices=list(THEMES), default="light")
    ap.add_argument("--ems", choices=["chosen", "all", "none"], default="chosen",
                    help="free spaces drawn in the paper figure (the HTML always shows all of them)")
    ap.add_argument("--panels", type=int, default=6, help="panels in the paper figure")
    ap.add_argument("--offline", action="store_true", help="inline plotly.js (~4 MB) so the HTML works without internet")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "viz"))
    args = ap.parse_args()

    c, d = load_instance(args)
    tr = trace_ems_projection(c, d)
    os.makedirs(args.out, exist_ok=True)
    html = os.path.join(args.out, "projection.html")
    build_html(tr, html, theme=args.theme, offline=args.offline)
    figs = build_figure(tr, os.path.join(args.out, "projection"), theme=args.theme, n_panels=args.panels, ems=args.ems)
    print(f"{len(tr.steps)} steps, placed {int(tr.placed.sum())}/{len(d)} ({tr.stop_reason})")
    for f in [html] + figs:
        print("wrote", f)


if __name__ == "__main__":
    main()
