import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import random
import math
import itertools
import torch
import plotly.graph_objects as go

import plotly.io as pio

pio.renderers.default = "browser"


def convert_to_vertices(centroids, dimensions):
    half_dims = dimensions / 2  # (BS, seq_len, 3)
    # Create 8 corner offsets (combinations of -1 and 1 in 3D)
    corner_offsets = torch.tensor(
        list(itertools.product([-1, 1], repeat=3)),
        dtype=centroids.dtype,
        device=centroids.device,
    )  # shape (8, 3)

    # Reshape for broadcasting: (1, 1, 8, 3)
    corner_offsets = corner_offsets.view(1, 1, 8, 3)

    # Expand centroid and half_dims to (BS, seq_len, 1, 3) for broadcasting
    centroid_exp = centroids.unsqueeze(2)
    half_dims_exp = half_dims.unsqueeze(2)

    # Compute vertices
    vertices = (
        centroid_exp + corner_offsets * half_dims_exp
    )  # shape: (BS, seq_len, 8, 3)
    return vertices


def convert_to_centroids_dims(corners: torch.Tensor):
    """
    Convert cuboid corners to centroids and dimensions.

    Args:
        corners: Tensor of shape (BS, seq_len, 8, 3)

    Returns:
        centroids: Tensor of shape (BS, seq_len, 3)
        dimensions: Tensor of shape (BS, seq_len, 3)
    """
    # Centroid = mean of all 8 corners
    centroids = corners.mean(dim=2)  # (BS, seq_len, 3)

    # Dimensions = max - min along the 8 corners
    max_coords = corners.max(dim=2).values  # (BS, seq_len, 3)
    min_coords = corners.min(dim=2).values  # (BS, seq_len, 3)
    dimensions = max_coords - min_coords  # (BS, seq_len, 3)

    return centroids, dimensions


#############################
# Data utilities
#############################


def generate_CSD(divisions,seed):
    """
    Divide a cuboid into smaller cuboids while maintaining the original volume and shape.
    Normalizes all coordinates and dimensions relative to the original container (1,1,1).
    """
    random.seed(seed)
    np.random.seed(seed)
    original_dimensions = 10, 10, 10
    quantized = True
    min_dim = 1
    length, width, height = original_dimensions
    cuboids = [(0, 0, 0, length, width, height)]  # Start with the full cuboid

    curr_divisions = 1
    attempts = 0
    max_attempts = 1000

    while curr_divisions < divisions and attempts < max_attempts:
        attempts += 1
        idx = random.randint(0, len(cuboids) - 1)
        x, y, z, l, w, h = cuboids.pop(idx)

        total_length = l + w + h
        probabilities = [l / total_length, w / total_length, h / total_length]
        split_dimension = random.choices(["length", "width", "height"], probabilities)[
            0
        ]

        def get_valid_split_points(size, min_dim):
            if size < 2 * min_dim:
                return []
            return [s for s in np.arange(min_dim, size, min_dim) if s <= size - min_dim]

        if split_dimension == "length" and l > 2 * min_dim:
            if quantized:
                valid_splits = get_valid_split_points(l, min_dim)
                if not valid_splits:
                    cuboids.append((x, y, z, l, w, h))
                    continue
                split_point = random.choice(valid_splits)
            else:
                split_point = random.uniform(min_dim, l - min_dim)
            cuboids.append((x, y, z, split_point, w, h))
            cuboids.append((x + split_point, y, z, l - split_point, w, h))
            curr_divisions += 1

        elif split_dimension == "width" and w > 2 * min_dim:
            if quantized:
                valid_splits = get_valid_split_points(w, min_dim)
                if not valid_splits:
                    cuboids.append((x, y, z, l, w, h))
                    continue
                split_point = random.choice(valid_splits)
            else:
                split_point = random.uniform(min_dim, w - min_dim)
            cuboids.append((x, y, z, l, split_point, h))
            cuboids.append((x, y + split_point, z, l, w - split_point, h))
            curr_divisions += 1

        elif split_dimension == "height" and h > 2 * min_dim:
            if quantized:
                valid_splits = get_valid_split_points(h, min_dim)
                if not valid_splits:
                    cuboids.append((x, y, z, l, w, h))
                    continue
                split_point = random.choice(valid_splits)
            else:
                split_point = random.uniform(min_dim, h - min_dim)
            cuboids.append((x, y, z, l, w, split_point))
            cuboids.append((x, y, z + split_point, l, w, h - split_point))
            curr_divisions += 1
        else:
            cuboids.append((x, y, z, l, w, h))

    # Normalize all positions and sizes to [0, 1] relative to container
    lx, ly, lz = original_dimensions
    normalized_cuboids = [[l / lx, w / ly, h / lz] for x, y, z, l, w, h in cuboids]

    return normalized_cuboids


def generate_RSD(num_cuboids,seed):
    container_dim = (10, 10, 10)
    random.seed(seed)
    np.random.seed(seed)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    L, W, H = container_dim
    cuboids = []

    for _ in range(num_cuboids):
        # 1. Sample dimensions (uniform integers in [2,5])
        l = random.randint(1, 5)
        w = random.randint(1, 5)
        h = random.randint(1, 5)

        cuboids.append([l, w, h])

    # 3. Normalize positions and dimensions to [0,1]
    normalized_cuboids = [[l / L, w / W, h / H] for l, w, h in cuboids]

    return normalized_cuboids


##############################
# Plotting utilities
##############################
import plotly.graph_objects as go
import numpy as np
import torch
import random

def plot_cuboids_pretty_streamlit(
    centroids, dimensions, colors=None, show_container=True, show_corner_points=False
):
    """
    Streamlit-friendly version of plot_cuboids_pretty_plotly.
    Returns a Plotly Figure object without calling fig.show().
    """

    if isinstance(centroids, torch.Tensor):
        centroids = centroids.cpu().numpy()
    if isinstance(dimensions, torch.Tensor):
        dimensions = dimensions.cpu().numpy()

    seq_len = centroids.shape[0]
    if seq_len == 0:
        return go.Figure()

    def get_vertices(centroid, dims):
        cx, cy, cz = centroid
        dx, dy, dz = dims
        x0, x1 = cx - dx / 2, cx + dx / 2
        y0, y1 = cy - dy / 2, cy + dy / 2
        z0, z1 = cz - dz / 2, cz + dz / 2
        return np.array(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ]
        )

    def get_faces(v_offset=0):
        return [
            [v_offset + 0, v_offset + 1, v_offset + 2],
            [v_offset + 0, v_offset + 2, v_offset + 3],
            [v_offset + 4, v_offset + 5, v_offset + 6],
            [v_offset + 4, v_offset + 6, v_offset + 7],
            [v_offset + 0, v_offset + 1, v_offset + 5],
            [v_offset + 0, v_offset + 5, v_offset + 4],
            [v_offset + 2, v_offset + 3, v_offset + 7],
            [v_offset + 2, v_offset + 7, v_offset + 6],
            [v_offset + 1, v_offset + 2, v_offset + 6],
            [v_offset + 1, v_offset + 6, v_offset + 5],
            [v_offset + 0, v_offset + 3, v_offset + 7],
            [v_offset + 0, v_offset + 7, v_offset + 4],
        ]

    all_vertices = []
    i_faces, j_faces, k_faces = [], [], []
    face_colors = []

    for idx in range(seq_len):
        centroid = centroids[idx]
        dims = dimensions[idx]
        if np.allclose(dims, [0, 0, 0]):
            continue

        color = (
            colors[idx]
            if colors is not None
            else [random.random() * 0.7 for _ in range(3)]
        )
        rgb = "rgb({},{},{})".format(*(int(c * 255) for c in color))

        v_offset = len(all_vertices)
        verts = get_vertices(centroid, dims)
        all_vertices.extend(verts)

        for f in get_faces(v_offset):
            i_faces.append(f[0])
            j_faces.append(f[1])
            k_faces.append(f[2])
            face_colors.append(rgb)

    if not all_vertices:
        return go.Figure()

    all_vertices = np.array(all_vertices)
    x, y, z = all_vertices[:, 0], all_vertices[:, 1], all_vertices[:, 2]

    fig = go.Figure()

    if show_corner_points:
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers",
                marker=dict(
                    size=5,
                    color="red",
                    symbol="circle",
                    line=dict(width=1, color="black"),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Mesh3d(
            x=x,
            y=y,
            z=z,
            i=i_faces,
            j=j_faces,
            k=k_faces,
            facecolor=face_colors,
            opacity=1.0,
            flatshading=True,
            showscale=False,
            hoverinfo="skip",
        )
    )

    # Container outline
    if show_container:
        box_min, box_max = -0.01, 1.01
        cube_lines = [
            [[box_min, box_min, box_min], [box_max, box_min, box_min]],
            [[box_max, box_min, box_min], [box_max, box_max, box_min]],
            [[box_max, box_max, box_min], [box_min, box_max, box_min]],
            [[box_min, box_max, box_min], [box_min, box_min, box_min]],
            [[box_min, box_min, box_max], [box_max, box_min, box_max]],
            [[box_max, box_min, box_max], [box_max, box_max, box_max]],
            [[box_max, box_max, box_max], [box_min, box_max, box_max]],
            [[box_min, box_max, box_max], [box_min, box_min, box_max]],
            [[box_min, box_min, box_min], [box_min, box_min, box_max]],
            [[box_max, box_min, box_min], [box_max, box_min, box_max]],
            [[box_max, box_max, box_min], [box_max, box_max, box_max]],
            [[box_min, box_max, box_min], [box_min, box_max, box_max]],
        ]
        for line in cube_lines:
            fig.add_trace(
                go.Scatter3d(
                    x=[line[0][0], line[1][0]],
                    y=[line[0][1], line[1][1]],
                    z=[line[0][2], line[1][2]],
                    mode="lines",
                    line=dict(
                        color="white", width=2
                    ),  # <-- changed from black to white
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-0.5, 1.5]),
            yaxis=dict(visible=False, range=[-0.5, 1.5]),
            zaxis=dict(visible=False, range=[-0.5, 1.5]),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=1),
            bgcolor="rgb(240,240,240)",  # light bin background
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        paper_bgcolor="#0e1117",  # dark app background
        font=dict(color="white"),
    )

    return fig


def plot_cuboids_pretty_plotly(
    centroids,
    dimensions,
    colors=None,
    save=False,
    name="PrettyPlot",
    show_container=True,
    show_corner_points=False,
):
    """
    Plot cuboids with solid faces and clean triangulated surfaces using Plotly.

    Args:
        centroids: np.ndarray or torch.Tensor of shape (seq_len, 3)
        dimensions: np.ndarray or torch.Tensor of shape (seq_len, 3)
        colors: List of RGB triples [r, g, b] in [0, 1] or None for random
        save: Whether to save to HTML
        name: Output file name
        show_container: Whether to draw bin boundary
    """
    if isinstance(centroids, torch.Tensor):
        centroids = centroids.cpu().numpy()
    if isinstance(dimensions, torch.Tensor):
        dimensions = dimensions.cpu().numpy()

    seq_len = centroids.shape[0]
    if seq_len == 0:
        print("No cuboids to plot.")
        return

    def get_vertices(centroid, dims):
        cx, cy, cz = centroid
        dx, dy, dz = dims
        x0, x1 = cx - dx / 2, cx + dx / 2
        y0, y1 = cy - dy / 2, cy + dy / 2
        z0, z1 = cz - dz / 2, cz + dz / 2
        return np.array(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],  # 0-3 bottom
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],  # 4-7 top
            ]
        )

    def get_faces(v_offset=0):
        # Return face indices with a given vertex offset
        return [
            [v_offset + 0, v_offset + 1, v_offset + 2],
            [v_offset + 0, v_offset + 2, v_offset + 3],  # bottom
            [v_offset + 4, v_offset + 5, v_offset + 6],
            [v_offset + 4, v_offset + 6, v_offset + 7],  # top
            [v_offset + 0, v_offset + 1, v_offset + 5],
            [v_offset + 0, v_offset + 5, v_offset + 4],  # front
            [v_offset + 2, v_offset + 3, v_offset + 7],
            [v_offset + 2, v_offset + 7, v_offset + 6],  # back
            [v_offset + 1, v_offset + 2, v_offset + 6],
            [v_offset + 1, v_offset + 6, v_offset + 5],  # right
            [v_offset + 0, v_offset + 3, v_offset + 7],
            [v_offset + 0, v_offset + 7, v_offset + 4],  # left
        ]

    all_vertices = []
    i_faces, j_faces, k_faces = [], [], []
    face_colors = []

    for idx in range(seq_len):
        centroid = centroids[idx]
        dims = dimensions[idx]
        if np.allclose(dims, [0, 0, 0]):
            continue

        color = (
            colors[idx]
            if colors is not None
            else [random.random() * 0.7 for _ in range(3)]
        )
        rgb = "rgb({},{},{})".format(*(int(c * 255) for c in color))

        v_offset = len(all_vertices)
        verts = get_vertices(centroid, dims)
        all_vertices.extend(verts)

        for f in get_faces(v_offset):
            i_faces.append(f[0])
            j_faces.append(f[1])
            k_faces.append(f[2])
            face_colors.append(rgb)

    if not all_vertices:
        print("No cuboids to plot.")
        return

    all_vertices = np.array(all_vertices)
    x, y, z = all_vertices[:, 0], all_vertices[:, 1], all_vertices[:, 2]

    fig = go.Figure()
    if show_corner_points:
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers",
                marker=dict(
                    size=5,
                    color="red",
                    symbol="circle",
                    line=dict(width=1, color="black"),
                ),
                name="Cuboid Corners",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Cuboid mesh
    fig.add_trace(
        go.Mesh3d(
            x=x,
            y=y,
            z=z,
            i=i_faces,
            j=j_faces,
            k=k_faces,
            facecolor=face_colors,
            opacity=1.0,
            flatshading=True,
            showscale=False,
            name="Cuboids",
            hoverinfo="skip",
        )
    )

    # Draw edges for each cuboid
    for idx in range(seq_len):
        centroid = centroids[idx]
        dims = dimensions[idx]
        if np.allclose(dims, [0, 0, 0]):
            continue
        verts = get_vertices(centroid, dims)
        # Define edges as pairs of vertex indices
        edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),  # bottom
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),  # top
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),  # verticals
        ]
        for e in edges:
            fig.add_trace(
                go.Scatter3d(
                    x=[verts[e[0]][0], verts[e[1]][0]],
                    y=[verts[e[0]][1], verts[e[1]][1]],
                    z=[verts[e[0]][2], verts[e[1]][2]],
                    mode="lines",
                    line=dict(color="black", width=3),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    # Optional: container wireframe (box outline)
    if show_container:
        box_min = -0.01
        box_max = 1.01
        cube_lines = [
            # bottom square
            [[box_min, box_min, box_min], [box_max, box_min, box_min]],
            [[box_max, box_min, box_min], [box_max, box_max, box_min]],
            [[box_max, box_max, box_min], [box_min, box_max, box_min]],
            [[box_min, box_max, box_min], [box_min, box_min, box_min]],
            # top square
            [[box_min, box_min, box_max], [box_max, box_min, box_max]],
            [[box_max, box_min, box_max], [box_max, box_max, box_max]],
            [[box_max, box_max, box_max], [box_min, box_max, box_max]],
            [[box_min, box_max, box_max], [box_min, box_min, box_max]],
            # verticals
            [[box_min, box_min, box_min], [box_min, box_min, box_max]],
            [[box_max, box_min, box_min], [box_max, box_min, box_max]],
            [[box_max, box_max, box_min], [box_max, box_max, box_max]],
            [[box_min, box_max, box_min], [box_min, box_max, box_max]],
        ]
        for line in cube_lines:
            fig.add_trace(
                go.Scatter3d(
                    x=[line[0][0], line[1][0]],
                    y=[line[0][1], line[1][1]],
                    z=[line[0][2], line[1][2]],
                    mode="lines",
                    line=dict(color="black", width=2),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        offset = 0.05

        # Left
        fig.add_trace(
            go.Scatter3d(
                x=[box_min - offset],
                y=[(box_min + box_max) / 2],
                z=[(box_min + box_max) / 2],
                mode="text",
                text=["Left"],
                textposition="middle center",
                textfont=dict(size=24, color="black"),
                showlegend=False,
            )
        )

        # Right
        fig.add_trace(
            go.Scatter3d(
                x=[box_max + offset],
                y=[(box_min + box_max) / 2],
                z=[(box_min + box_max) / 2],
                mode="text",
                text=["Right"],
                textposition="middle center",
                textfont=dict(size=24, color="black"),
                showlegend=False,
            )
        )

        # Front
        fig.add_trace(
            go.Scatter3d(
                x=[(box_min + box_max) / 2],
                y=[box_max + offset],
                z=[(box_min + box_max) / 2],
                mode="text",
                text=["Front"],
                textposition="middle center",
                textfont=dict(size=24, color="black"),
                showlegend=False,
            )
        )

        # Back
        fig.add_trace(
            go.Scatter3d(
                x=[(box_min + box_max) / 2],
                y=[box_min - offset],
                z=[(box_min + box_max) / 2],
                mode="text",
                text=["Back"],
                textposition="middle center",
                textfont=dict(size=24, color="black"),
                showlegend=False,
            )
        )

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-0.5, 1.5]),
            yaxis=dict(visible=False, range=[-0.5, 1.5]),
            zaxis=dict(visible=False, range=[-0.5, 1.5]),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=1),
            bgcolor="rgb(240,240,240)",
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
    )

    if save:
        fig.write_html(f"{name}.html")

    fig.show()
