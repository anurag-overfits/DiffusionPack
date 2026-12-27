import torch
import numpy as np
from torch.nn.functional import pad
import plotly.graph_objects as go
import plotly.io as pio
from BPP_experiments.util import convert_to_vertices, convert_to_centroids_dims
from line_profiler import profile
from BPP_experiments.util import plot_cuboids_pretty_plotly

pio.renderers.default = "browser"

def resolve_support_and_project(
    centroids: torch.Tensor,
    dimensions: torch.Tensor,
    placed_mask: torch.Tensor,
    xy_overlap_tolerance: float = 0.01,
):
    """
    Project cuboids downward so each sits either on the ground (z=0)
    or supported by cuboids beneath it that overlap in XY.
    """
    BS, seq_len, _ = centroids.shape

    half_dims = dimensions / 2.0
    new_centroids = centroids.clone()

    # Sort indices bottom-to-top (z increasing)
    z_sorted_idx = torch.argsort(centroids[..., 2], dim=1)

    for b in range(BS):
        # Current batch mask
        valid = placed_mask[b]
        if not valid.any():
            continue

        idxs = z_sorted_idx[b, valid[z_sorted_idx[b]]]
        placed_min_z = []
        placed_max_z = []
        placed_min_xy = []
        placed_max_xy = []

        for i in idxs:
            cur_c = new_centroids[b, i]
            cur_dim = dimensions[b, i]
            cur_half = cur_dim / 2.0

            cur_min_xy = cur_c[:2] - cur_half[:2]
            cur_max_xy = cur_c[:2] + cur_half[:2]

            # Ground support by default
            best_z = 0.0

            # Check for overlap with already placed cuboids
            if placed_min_z:
                min_xy = torch.stack(placed_min_xy)
                max_xy = torch.stack(placed_max_xy)
                max_z = torch.tensor(placed_max_z, device=centroids.device)

                x_overlap = torch.clamp(
                    torch.minimum(cur_max_xy[0], max_xy[:, 0]) - torch.maximum(cur_min_xy[0], min_xy[:, 0]),
                    min=0.0,
                )
                y_overlap = torch.clamp(
                    torch.minimum(cur_max_xy[1], max_xy[:, 1]) - torch.maximum(cur_min_xy[1], min_xy[:, 1]),
                    min=0.0,
                )

                support_mask = (x_overlap >= xy_overlap_tolerance) & (y_overlap >= xy_overlap_tolerance)
                if support_mask.any():
                    best_z = torch.max(max_z[support_mask]).item()

            # Update this cuboid's z so its bottom = best_z
            new_centroids[b, i, 2] = best_z + cur_half[2]

            # Record for future supports
            placed_min_xy.append(cur_min_xy)
            placed_max_xy.append(cur_max_xy)
            placed_min_z.append(best_z)
            placed_max_z.append(best_z + cur_dim[2])

    return new_centroids, placed_mask

@torch.jit.script
def resolve_support_and_project_vectorized(
    centroids: torch.Tensor,
    dimensions: torch.Tensor,
    placed_mask: torch.Tensor,
    xy_overlap_tolerance: float = 1e-3,
    z_tol: float = 1e-6,
):
    """
    Vectorized projection: for each cuboid i, find supporting cuboids j that:
      - overlap in XY by at least xy_overlap_tolerance
      - have their TOP <= bottom_i + z_tol  (i.e., are below i)
      - are marked placed in placed_mask

    Then set centroid_z of i so its bottom sits on the highest supporting top (or z=0 ground).
    Works batch-wise without sorting.
    """
    BS, N, _ = centroids.shape
    device = centroids.device
    dtype = centroids.dtype

    half_dims = dimensions / 2.0

    # XY min/max
    min_xy = centroids[..., :2] - half_dims[..., :2]   # [B, N, 2]
    max_xy = centroids[..., :2] + half_dims[..., :2]   # [B, N, 2]

    # pairwise expansion
    min_xy_i = min_xy[:, :, None, :]   # [B, N, 1, 2]
    max_xy_i = max_xy[:, :, None, :]
    min_xy_j = min_xy[:, None, :, :]   # [B, 1, N, 2]
    max_xy_j = max_xy[:, None, :, :]

    # XY overlap length along each axis
    x_overlap = torch.clamp(
        torch.minimum(max_xy_i[..., 0], max_xy_j[..., 0])
        - torch.maximum(min_xy_i[..., 0], min_xy_j[..., 0]),
        min=0.0,
    )
    y_overlap = torch.clamp(
        torch.minimum(max_xy_i[..., 1], max_xy_j[..., 1])
        - torch.maximum(min_xy_i[..., 1], min_xy_j[..., 1]),
        min=0.0,
    )

    overlap_mask = (x_overlap >= xy_overlap_tolerance) & (y_overlap >= xy_overlap_tolerance)  # [B, N, N]

    # Heights: top_j and bottom_i
    top_j = (centroids[..., 2][:, None, :] + half_dims[..., 2][:, None, :])  # [B, 1, N] -> broadcast to [B,N,N]
    bottom_i = (centroids[..., 2][:, :, None] - half_dims[..., 2][:, :, None])  # [B, N, 1]

    # j is below i if top_j <= bottom_i + z_tol
    below_mask = top_j <= (bottom_i + z_tol)  # [B, N, N]

    # placed mask applied pairwise (only consider j that are placed and i that are placed)
    valid = (placed_mask > 0) if not placed_mask.dtype == torch.bool else placed_mask  # [B, N]
    valid_pair = valid.unsqueeze(1) & valid.unsqueeze(2)  # [B, N, N]

    support_mask = overlap_mask & below_mask & valid_pair

    # For supported pairs, consider supporting top height; else set to -inf so it doesn't affect max
    neg_inf = torch.full_like(top_j, -1e9)
    support_tops = torch.where(support_mask, top_j, neg_inf)  # [B, N, N]

    # best supporting top for each i is the max over j
    best_support_top, _ = torch.max(support_tops, dim=-1)  # [B, N]

    # If no support found, best_support_top will be -1e9; replace those with ground 0
    no_support = best_support_top < -1e8
    best_support_top = torch.where(no_support, torch.zeros_like(best_support_top), best_support_top)

    # New centroid z so bottom_i == best_support_top
    dims_z = dimensions[..., 2]  # [B, N]
    new_z = best_support_top + dims_z / 2.0  # [B, N]

    # Keep original z for boxes that aren't marked placed (optional: depends on intended behavior)
    # If you want to only move 'placed' boxes then:
    new_centroids = centroids.clone()
    new_centroids[..., 2] = torch.where(valid, new_z, centroids[..., 2])

    return new_centroids, placed_mask


class ProjectionVanilla:
    def __init__(self):
        pass

    def project_cuboids_2_with_mask(
        self,
        centroids: torch.Tensor,
        dimensions: torch.Tensor,
    ):
        BS, seq_len, _ = centroids.shape
        placed_mask = torch.ones(BS, seq_len, dtype=torch.bool, device=centroids.device)
        return placed_mask

    def remove_outside_container(
        self,
        centroids: torch.Tensor,
        dimensions: torch.Tensor,
        placed_mask: torch.Tensor,
    ):
        """
        Remove cuboids whose min/max coordinates extend outside [0,1]^3.
        """
        half_dims = dimensions / 2
        min_coords = centroids - half_dims
        max_coords = centroids + half_dims

        inside_mask = (
            (min_coords >= 0).all(dim=-1) &
            (max_coords <= 1).all(dim=-1)
        )

        placed_mask = placed_mask & inside_mask
        return placed_mask

    def project_cuboids_2(
        self,
        centroids: torch.Tensor,
        dimensions: torch.Tensor,
        inpainting_constraints: dict = None
    ):
        orig_device = centroids.device
        centroids = centroids.to("cpu")
        dimensions = dimensions.to("cpu")

        placed_mask = self.project_cuboids_2_with_mask(centroids, dimensions)
        projected_centroids, placed_mask = resolve_support_and_project(
            centroids, dimensions, placed_mask,xy_overlap_tolerance=0.1
        )

        # Remove cuboids outside [0,1]^3
        placed_mask = self.remove_outside_container(
            projected_centroids, dimensions, placed_mask
        )

        projected_centroids[~placed_mask] = -1.0

        return projected_centroids.to(orig_device), placed_mask.to(orig_device)


class ProjectionsThroughPoints:
    def __init__(self, method="CP"):
        self.method = method

    def compute_feasibility_masks(
        self,
        cuboids: torch.Tensor,
        placed_cuboids: torch.Tensor,
        placed_mask: torch.Tensor,
        corner_points: torch.Tensor,
        container_tol: float = 0.0001,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes feasibility masks for placing unplaced cuboids at corner points.

        Args:
            cuboids (torch.Tensor): (BS, seq_len, 8, 3) All cuboid corners.
            placed_cuboids (torch.Tensor): (BS, seq_len, 8, 3) Placed cuboids (others should be -1).
            placed_mask (torch.Tensor): (BS, seq_len) Boolean mask of placed cuboids.
            corner_points (torch.Tensor): (BS, N_cp, 3) Corner points for projection.

        Returns:
            feasibility_mask (torch.Tensor): (BS, N_cp, seq_len),
                True if placement is feasible (no overlap + within bounds).
            overlap_mask (torch.Tensor): (BS, N_cp, seq_len),
                True if cuboid does not overlap with any placed cuboids.
            outside_container_mask (torch.Tensor): (BS, N_cp, seq_len),
                True if cuboid stays within [0, 1] bounds when placed.
        """
        BS, seq_len, _, _ = cuboids.shape
        N_cp = corner_points.shape[1]
        device = cuboids.device

        # Get the min corner (corner 0) of unplaced cuboids
        unplaced_min_corner = cuboids[:, :, 0, :]  # (BS, seq_len, 3)

        # Compute AABB dimensions of cuboids
        cuboid_min = cuboids.min(dim=2).values  # (BS, seq_len, 3)
        cuboid_max = cuboids.max(dim=2).values  # (BS, seq_len, 3)
        dimensions = cuboid_max - cuboid_min  # (BS, seq_len, 3)

        # Compute shift vectors for projecting onto corner points
        shift_vectors = (
            corner_points[:, :, None, :] - unplaced_min_corner[:, None, :, :]
        )  # (BS, N_cp, seq_len, 3)

        # Shift cuboids to corner points
        shifted_min = (
            cuboid_min[:, None, :, :] + shift_vectors
        )  # (BS, N_cp, seq_len, 3)
        shifted_max = shifted_min + dimensions[:, None, :, :]  # (BS, N_cp, seq_len, 3)

        # Check if projected cuboids are inside [0, 1]^3
        inside_min = shifted_min >= 0.0 - container_tol
        inside_max = shifted_max <= 1.0 + container_tol
        inside_bounds = inside_min & inside_max
        outside_container_mask = inside_bounds.all(dim=-1)  # (BS, N_cp, seq_len)

        # Extract only placed cuboids
        # This operation cannot be parallelized I think.
        # Because of the differnt dimensions along different lines, we need to handle this through a
        # loop over batch
        # valid_placed = placed_mask[:, :, None, None].expand_as(placed_cuboids)
        # placed_cuboids_only = placed_cuboids[valid_placed].view(
        #     BS, -1, 8, 3
        # )  # (BS, num_placed, 8, 3)
        BS, N, _, _ = placed_cuboids.shape
        # Get number of valid cuboids per batch
        num_valid = placed_mask.sum(dim=1)

        max_valid = num_valid.max().item()
        device = placed_cuboids.device

        # Prepare padded output
        placed_cuboids_only = torch.zeros((BS, max_valid, 8, 3), device=device)

        for b in range(BS):
            valid = placed_mask[b]  # (N,)
            selected = placed_cuboids[b][valid]  # (num_valid_b, 8, 3)
            placed_cuboids_only[b, : selected.shape[0]] = selected

        # If no cuboids have been placed, return trivial masks
        if placed_cuboids_only.shape[1] == 0:
            overlap_mask = torch.ones(
                BS, N_cp, seq_len, dtype=torch.bool, device=device
            )
            feasibility_mask = overlap_mask & outside_container_mask
            return feasibility_mask, overlap_mask, outside_container_mask

        # Compute AABB of placed cuboids
        placed_min = placed_cuboids_only.min(dim=2).values[
            :, :, None, None, :
        ]  # (BS, num_placed, 1, 1, 3)
        placed_max = placed_cuboids_only.max(dim=2).values[
            :, :, None, None, :
        ]  # (BS, num_placed, 1, 1, 3)

        # Expand shifted cuboid bounds
        shifted_min = shifted_min[:, None, :, :, :]  # (BS, 1, N_cp, seq_len, 3)
        shifted_max = shifted_max[:, None, :, :, :]  # (BS, 1, N_cp, seq_len, 3)

        # Check AABB non-overlap condition
        no_overlap = ((shifted_max <= placed_min) | (shifted_min >= placed_max)).any(
            dim=-1
        )  # (BS, num_placed, N_cp, seq_len)
        overlap_mask = no_overlap.all(dim=1)  # (BS, N_cp, seq_len)

        # Final feasibility: no overlap AND within container
        feasibility_mask = overlap_mask & outside_container_mask
        return feasibility_mask, overlap_mask, outside_container_mask

    def generate_new_extreme_points(
        self,
        BS: int,
        device: torch.device,
        batch_indices: torch.Tensor,
        translated_cuboids: torch.Tensor,  # (valid_BS, 8, 3)
        corner_points: torch.Tensor,  # (BS, N_cp, 3)
    ) -> torch.Tensor:
        """
        Generate updated extreme placement points (bin-packing heuristic) after placing new cuboids.

        Args:
            BS: Batch size
            device: Torch device
            batch_indices: Indices of batches where cuboids were placed (valid_BS,)
            translated_cuboids: Translated cuboids (valid_BS, 8, 3)
            corner_points: Existing corner points (BS, N_cp, 3)

        Returns:
            updated_corner_points: (BS, N_cp + 3, 3)
        """
        valid_BS = translated_cuboids.shape[0]

        # Find min/max along each axis
        min_xyz, _ = translated_cuboids.min(dim=1)  # (valid_BS, 3)
        max_xyz, _ = translated_cuboids.max(dim=1)  # (valid_BS, 3)

        # Extreme-corner heuristic: choose outward-facing corners
        extreme_points = torch.stack(
            [
                torch.stack(
                    [max_xyz[:, 0], min_xyz[:, 1], min_xyz[:, 2]], dim=-1
                ),  # extreme along +x
                torch.stack(
                    [min_xyz[:, 0], max_xyz[:, 1], min_xyz[:, 2]], dim=-1
                ),  # extreme along +y
                torch.stack(
                    [min_xyz[:, 0], min_xyz[:, 1], max_xyz[:, 2]], dim=-1
                ),  # extreme along +z
            ],
            dim=1,
        )  # (valid_BS, 3, 3)

        # Prepare placeholder for all batches
        new_extreme_points = torch.zeros(BS, 3, 3, device=device)
        new_extreme_points[batch_indices] = extreme_points

        # Append to existing corner_points
        updated_corner_points = torch.cat([corner_points, new_extreme_points], dim=1)

        return updated_corner_points

    def generate_new_corner_points(
        self,
        BS: int,
        device: torch.device,
        batch_indices: torch.Tensor,
        translated_cuboids: torch.Tensor,
        corner_points: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate updated corner points after placing new cuboids.

        Args:
            BS: Batch size
            device: Torch device
            batch_indices: Indices of batches where cuboids were placed (valid_BS,)
            translated_cuboids: Translated cuboids (valid_BS, 8, 3)
            corner_points: Existing corner points (BS, N_cp, 3)

        Returns:
            updated_corner_points: (BS, N_cp + 8, 3)
        """
        new_corner_points = torch.zeros(BS, 8, 3, device=device)
        new_corner_points[batch_indices] = translated_cuboids
        updated_corner_points = torch.cat([corner_points, new_corner_points], dim=1)
        return updated_corner_points

    def place_best_cuboids_per_batch(
        self,
        cuboids: torch.Tensor,  # (BS, seq_len, 8, 3)
        placed_cuboids: torch.Tensor,  # (BS, seq_len, 8, 3)
        placed_mask: torch.Tensor,  # (BS, seq_len)
        corner_points: torch.Tensor,  # (BS, N_cp, 3)
        dists: torch.Tensor,  # (BS, N_cp, seq_len)
        overlap_mask: torch.Tensor,  # (BS, N_cp, seq_len)
        inpaint_constraints={},
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Places the best cuboid for each batch at the closest valid corner point,
        using only the minimum corner of the cuboid for projection.

        Returns:
            updated_placed_cuboids: Tensor with placed cuboids
            updated_placed_mask: Boolean mask of placed cuboids
            updated_corner_points: Tensor of corner points after new placements
        """
        BS, N_cp, seq_len = dists.shape
        device = cuboids.device

        # Apply overlap mask
        valid_dists = dists.masked_fill(
            ~overlap_mask, float("inf")
        )  # (BS, N_cp, seq_len)

        # Flatten and get min indices
        valid_dists_flat = valid_dists.view(BS, -1)  # (BS, N_cp * seq_len)

        # TODO: add constraint-based selection logic here
        min_dists, min_indices = valid_dists_flat.min(dim=-1)  # (BS,)

        # Decode indices
        cp_idx = min_indices // seq_len
        cuboid_idx = min_indices % seq_len
        batch_indices = torch.arange(BS, device=device)

        # Filter valid batches
        valid_batch_mask = min_dists != float("inf")
        batch_indices = batch_indices[valid_batch_mask]

        if batch_indices.numel() == 0:
            return placed_cuboids, placed_mask, corner_points  # No updates

        cp_idx = cp_idx[valid_batch_mask]
        cuboid_idx = cuboid_idx[valid_batch_mask]

        # Select cuboids to place
        selected_cuboids = cuboids[batch_indices, cuboid_idx]  # (valid_BS, 8, 3)
        selected_min_corners = selected_cuboids[:, 0, :]  # (valid_BS, 3), only corner 0
        selected_target_corners = corner_points[batch_indices, cp_idx]  # (valid_BS, 3)

        # Translate cuboids so their min corner matches the chosen corner point
        shifts = selected_target_corners - selected_min_corners  # (valid_BS, 3)
        translated_cuboids = selected_cuboids + shifts[:, None, :]  # (valid_BS, 8, 3)

        # Update placed cuboids and mask
        placed_cuboids[batch_indices, cuboid_idx] = translated_cuboids
        placed_mask[batch_indices, cuboid_idx] = True

        # Generate new corner points via helper function
        if self.method == "CP":
            updated_corner_points = self.generate_new_corner_points(
                BS, device, batch_indices, translated_cuboids, corner_points
            )
        elif self.method == "EP":
            updated_corner_points = self.generate_new_extreme_points(
                BS, device, batch_indices, translated_cuboids, corner_points
            )

        return placed_cuboids, placed_mask, updated_corner_points

    @profile
    def project_cuboids_2(
        self,
        centroids: torch.Tensor,
        dimensions: torch.Tensor,
        inpaint_constraints: dict,
    ):
        cuboids = convert_to_vertices(
            centroids, dimensions
        )  # shape: (BS, seq_len, 8, 3)
        BS, seq_len, _, _ = cuboids.shape
        orig_device = cuboids.device
        cuboids = cuboids.to("cpu")
        device = cuboids.device

        placed_mask = torch.zeros(BS, seq_len, dtype=torch.bool, device=device)
        placed_cuboids = torch.full_like(cuboids, fill_value=-1)
        corner_points = torch.zeros(BS, 1, 3, device=device)  # (BS, num_corner_pts, 3)

        for step in range(seq_len):
            # Mask for unplaced cuboids
            unplaced_mask = ~placed_mask  # (BS, seq_len)

            # Use only the minimum corner (corner 0)
            unplaced_min_corners = cuboids[:, :, 0, :]  # (BS, seq_len, 3)
            unplaced_min_corners = unplaced_min_corners.masked_fill(
                placed_mask[:, :, None], float("inf")
            )  # (BS, seq_len, 3)

            # Compute pairwise distances between corner points and min corners
            cp_exp = corner_points[:, :, None, :]  # (BS, N_cp, 1, 3)
            uc_exp = unplaced_min_corners[:, None, :, :]  # (BS, 1, seq_len, 3)

            dists = torch.norm(cp_exp - uc_exp, dim=-1)  # (BS, N_cp, seq_len)

            # Compute valid placement mask
            # import ipdb; ipdb.set_trace()
            feasibility_mask, overlap_mask, container_mask = (
                self.compute_feasibility_masks(
                    cuboids, placed_cuboids, placed_mask, corner_points
                )
            )  # (BS, N_cp, seq_len)

            placed_cuboids, placed_mask, corner_points = (
                self.place_best_cuboids_per_batch(
                    cuboids=cuboids,
                    placed_cuboids=placed_cuboids,
                    placed_mask=placed_mask,
                    corner_points=corner_points,
                    dists=dists,
                    overlap_mask=feasibility_mask,
                    inpaint_constraints=inpaint_constraints,
                )
            )

        projected_centroids, _ = convert_to_centroids_dims(placed_cuboids)
        return projected_centroids.to(orig_device), placed_mask.to(orig_device)

    def satisfy_inpainting_constraints(
        self, constraint, centroid: torch.Tensor
    ) -> bool:
        """
        Checks if the given centroid satisfies the specified inpainting constraints.

        Args:
            constraint (dict): A dictionary specifying axis constraints with keys as 'x', 'y', 'z'
                            and values as the required positions (floats).
            centroid (torch.Tensor): A tensor representing the coordinates of the centroid (shape: [3]).

        Returns:
            bool: True if the centroid satisfies all constraints, False otherwise.
        """
        dim_map = {"x": 0, "y": 1, "z": 2}
        for axis, value in constraint.items():
            idx = dim_map[axis]
            if not torch.isclose(
                centroid[idx],
                torch.tensor(value, dtype=centroid.dtype, device=centroid.device),
                atol=1e-4,
            ):
                return False
        return True


class ProjectionsThroughEMS:
    def __init__(self):
        pass

    def satisfy_inpainting_constraints(self, constraint, centroid_candidate):
        # keep your custom logic here; default is True
        return True

    def _vectorized_overlap_any(
        self, cand_mins, cand_maxs, placed_mins, placed_maxs, eps=1e-3
    ):
        """
        Vectorized check whether each candidate overlaps ANY placed box.
        cand_mins: (C, 3) or (C,1,3)  -- C candidates
        cand_maxs: (C, 3)
        placed_mins: (P, 3)
        placed_maxs: (P, 3)
        Returns: overlap_any: (C,) boolean, True if candidate overlaps any placed box.
        """
        if placed_mins is None or placed_mins.numel() == 0:
            return torch.zeros(
                cand_mins.shape[0], dtype=torch.bool, device=cand_mins.device
            )

        # Expand to (C, P, 3)
        C = cand_mins.shape[0]
        P = placed_mins.shape[0]
        cand_mins_e = cand_mins.unsqueeze(1).expand(C, P, 3)
        cand_maxs_e = cand_maxs.unsqueeze(1).expand(C, P, 3)
        placed_mins_e = placed_mins.unsqueeze(0).expand(C, P, 3)
        placed_maxs_e = placed_maxs.unsqueeze(0).expand(C, P, 3)

        # For overlap on a single placed box: must have overlap on all axes
        # axis_overlap = (cand_min < placed_max - eps) & (cand_max > placed_min + eps)  -> shape (C, P, 3)
        axis_overlap = (cand_mins_e < (placed_maxs_e - eps)) & (
            cand_maxs_e > (placed_mins_e + eps)
        )
        # overlap with a placed box if all three axes overlap
        box_overlap = axis_overlap.all(dim=2)  # (C, P)
        # candidate overlaps any placed box if any True in P
        overlap_any = box_overlap.any(dim=1)  # (C,)
        return overlap_any

    def project_cuboids_2(
        self, Centroids: torch.Tensor, Dimensions: torch.Tensor, constraints: dict
    ):
        """
        Vectorized-ish EMS placement. Returns fixed_centroids (BS, seq_len, 3) and placed_masks (BS, seq_len).
        """
        if not isinstance(Centroids, torch.Tensor):
            Centroids = torch.as_tensor(Centroids)
        if not isinstance(Dimensions, torch.Tensor):
            Dimensions = torch.as_tensor(Dimensions)
        orig_device=Centroids.device
        Centroids = Centroids.cpu()
        Dimensions = Dimensions.cpu()
        device = Centroids.device
        common_dtype = torch.promote_types(Centroids.dtype, Dimensions.dtype)
        Centroids = Centroids.to(common_dtype)
        Dimensions = Dimensions.to(common_dtype)

        BS, seq_len, _ = Centroids.shape
        fixed_centroids = torch.zeros_like(Centroids)
        placed_masks = torch.zeros((BS, seq_len), dtype=torch.bool, device=device)
        epsilon = 1e-3

        # Precompute the 8 corner selector coefficients (2 choices per axis)
        # will be used to form the 8 corner options as linear combinations
        # selector shape: (8,3) with entries 0 or 1 meaning choose ems_min or ems_max - dim
        selector = torch.tensor(
            [[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)],
            device=device,
            dtype=common_dtype,
        )  # (8,3)

        for b in range(BS):
            inpaint_constraints = constraints.get(b, {})
            centroids = Centroids[b]  # (seq_len, 3)
            dims = Dimensions[b]  # (seq_len, 3)

            # EMS list as two tensors of shape (N_ems, 3)
            EMS_mins = [torch.zeros(3, device=device, dtype=common_dtype)]
            EMS_maxs = [torch.ones(3, device=device, dtype=common_dtype)]

            placed_mins = []
            placed_maxs = []

            to_place = list(range(seq_len))
            # save_list=[]
            while len(to_place) > 0:
                # gather dims and centroids for items-to-place
                idxs = torch.tensor(to_place, device=device, dtype=torch.long)
                d_dims = dims[idxs]  # (T,3)
                d_cents = centroids[idxs]  # (T,3)
                T = d_dims.shape[0]

                # Build EMS tensors
                if len(EMS_mins) == 0:
                    # no EMS left -> cannot place remaining items
                    for ii in to_place:
                        fixed_centroids[b, ii] = torch.tensor(
                            [-1.0, -1.0, -1.0], device=device
                        )
                    break

                ems_min_tensor = torch.stack(EMS_mins, dim=0)  # (E,3)
                ems_max_tensor = torch.stack(EMS_maxs, dim=0)  # (E,3)
                E = ems_min_tensor.shape[0]

                # Check fit: for each (T, E), ems_max - ems_min >= dim
                # Expand to (T, E, 3)
                ems_span = ems_max_tensor.unsqueeze(0) - ems_min_tensor.unsqueeze(
                    0
                )  # (1,E,3) expanded later
                ems_span = ems_span.expand(T, E, 3)  # (T, E, 3)
                d_dims_e = d_dims.unsqueeze(1).expand(T, E, 3)  # (T,E,3)
                fit_mask = (ems_span + 1e-6 >= d_dims_e).all(dim=2)  # (T, E)

                # For feasible (t,e) generate 8 corner options each -> total candidates C = sum feasible * 8
                # We'll vectorize by building a (T, E, 8, 3) tensor of min_corner candidates
                # Compute base_low = ems_min, base_high = ems_max - dim
                base_low = ems_min_tensor.unsqueeze(0).expand(T, E, 3)  # (T,E,3)
                base_high = ems_max_tensor.unsqueeze(0) - d_dims_e  # (T,E,3)
                # Combine low/high per axis using selector: create (T,E,8,3)
                # First: stack low and high into shape (T,E,2,3)
                low_high = torch.stack([base_low, base_high], dim=2)  # (T, E, 2, 3)
                # Now index using selector (8,3) -> produce (T,E,8,3)
                # We use selector as indices 0/1 per axis:
                sel = selector.long()  # (8,3)
                # Gather per axis:
                # For axis 0:
                axis0 = low_high[:, :, sel[:, 0], 0].unsqueeze(-1)  # (T,E,8,1)
                axis1 = low_high[:, :, sel[:, 1], 1].unsqueeze(-1)
                axis2 = low_high[:, :, sel[:, 2], 2].unsqueeze(-1)
                min_corners = torch.cat([axis0, axis1, axis2], dim=3)  # (T,E,8,3)

                # Compute max corners and centroids of candidates
                dim_exp = d_dims.unsqueeze(1).unsqueeze(2)  # (T,E,1,3)
                max_corners = min_corners + dim_exp  # (T,E,8,3)
                centroid_candidates = (min_corners + max_corners) / 2  # (T,E,8,3)

                # Validity checks:
                # 1) Fit mask per (T,E) -> expand to (T,E,8)
                fit_mask_8 = fit_mask.unsqueeze(2).expand(T, E, 8)

                # 2) inside [0,1] cube: min>=0-eps and max<=1+eps
                inside_min = (min_corners >= (-1e-6)).all(dim=3)  # (T,E,8)
                inside_max = (max_corners <= (1.001)).all(dim=3)  # (T,E,8)
                inside_mask = inside_min & inside_max

                # 4) Overlap with placed boxes (vectorized)
                # Flatten candidate min/max to (C,3)
                T_E_8 = T * E * 8
                min_flat = min_corners.reshape(T_E_8, 3)
                max_flat = max_corners.reshape(T_E_8, 3)

                if len(placed_mins) == 0:
                    placed_min_tensor = None
                    placed_max_tensor = None
                else:
                    placed_min_tensor = torch.stack(placed_mins, dim=0)  # (P,3)
                    placed_max_tensor = torch.stack(placed_maxs, dim=0)  # (P,3)

                overlap_any_flat = self._vectorized_overlap_any(
                    min_flat,
                    max_flat,
                    placed_min_tensor,
                    placed_max_tensor,
                    eps=epsilon,
                )
                overlap_any = overlap_any_flat.reshape(T, E, 8)  # (T,E,8)

                # Final feasibility mask
                feasible = fit_mask_8 & inside_mask & (~overlap_any)  # (T,E,8)

                # If no feasible candidate at all:
                if not feasible.any():
                    for ii in to_place:
                        fixed_centroids[b, ii] = torch.tensor(
                            [-1.0, -1.0, -1.0], device=device
                        )
                    break

                # Compute distances only for feasible candidates
                # Expand centroids of items: (T,1,1,3) -> (T,E,8,3)
                cent_exp = d_cents.unsqueeze(1).unsqueeze(2).expand(T, E, 8, 3)
                diffs = cent_exp - centroid_candidates  # (T,E,8,3)
                dists = torch.linalg.norm(diffs, dim=3)  # (T,E,8)

                # Masked distances: set infeasible to +inf
                INF = torch.tensor(1e9, device=device, dtype=common_dtype)
                dists_masked = torch.where(feasible, dists, INF)

                # Find best candidate (min distance)
                # flatten (T*E*8) and argmin
                dists_flat = dists_masked.reshape(-1)
                best_idx_flat = torch.argmin(dists_flat)
                # Convert flat index back to (t, e, k)
                total = T * E * 8
                best_idx = int(best_idx_flat.item())
                t = best_idx // (E * 8)
                rem = best_idx % (E * 8)
                e = rem // 8
                k = rem % 8
                chosen_item = to_place[t]  # original item index

                # Extract chosen min/max/centroid and EMS
                chosen_min = min_corners[t, e, k]  # (3,)
                chosen_max = max_corners[t, e, k]
                chosen_cent = centroid_candidates[t, e, k]
                ems_min = ems_min_tensor[e]
                ems_max = ems_max_tensor[e]

                # Commit placement
                fixed_centroids[b, chosen_item] = chosen_cent
                placed_masks[b, chosen_item] = True
                placed_mins.append(chosen_min.clone())
                placed_maxs.append(chosen_max.clone())

                # remove chosen item from to_place
                to_place.pop(t)

                # remove chosen EMS (e) from EMS_mins / EMS_maxs and add splits
                del EMS_mins[e]
                del EMS_maxs[e]

                # Split chosen EMS into up to 6 new regions around the placed box
                for axis in range(3):
                    # below
                    if chosen_min[axis] > ems_min[axis] + 1e-9:
                        new_min = ems_min.clone()
                        new_max = ems_max.clone()
                        new_max[axis] = chosen_min[axis]
                        if torch.all(new_max - new_min > 1e-6):
                            EMS_mins.append(new_min)
                            EMS_maxs.append(new_max)

                    # above
                    if chosen_max[axis] < ems_max[axis] - 1e-9:
                        new_min = ems_min.clone()
                        new_max = ems_max.clone()
                        new_min[axis] = chosen_max[axis]
                        if torch.all(new_max - new_min > 1e-6):
                            EMS_mins.append(new_min)
                            EMS_maxs.append(new_max)
                # save_list.append(fixed_centroids)
            # import pickle
            # if b==264:
            #     with open(f"ems_save_list_batch_{b}.pkl", "wb") as f:
            #         pickle.dump(save_list, f)
            # end while to_place
        fixed_centroids = fixed_centroids.to(orig_device)
        placed_masks = placed_masks.to(orig_device)
        return fixed_centroids, placed_masks


class ProjectionsThroughEMSVectorized:
    """
    Batch-parallel ("vectorized") re-implementation of ProjectionsThroughEMS.

    Same Empty-Maximal-Space greedy algorithm, but the per-sample
    ``for b in range(BS)`` loop is removed: every sample in the batch is
    processed simultaneously inside a single sequential loop over placement
    steps (``range(seq_len)``), exactly like ``ProjectionsThroughPoints`` does
    for corner points.

    State carried across steps (all batched on the input device):
        ems_min, ems_max : (BS, E, 3)   padded empty-maximal-space boxes
        ems_valid        : (BS, E)      bool, which EMS slots are live
        placed_min/max   : (BS, N, 3)   AABBs of placed boxes (slot == item idx)
        placed_mask      : (BS, N)      bool, which items are placed
        fixed_centroids  : (BS, N, 3)   output centroids (-1 for unplaced)

    Each step (vectorized over the whole batch):
        1. enumerate candidates (item, EMS, corner) -> (BS, N, E, 8)
        2. mask by fit / inside-container / non-overlap-with-placed
        3. pick, per batch row, the feasible candidate whose resulting centroid
           is closest to the predicted (diffusion) centroid -- one flattened
           ``argmin`` over (N*E*8), no Python ``.item()`` sync
        4. scatter the placement and split the chosen EMS into <= 6 children
        5. drop dead EMS slots and compact the buffer (keeping creation order). Duplicate
           EMS are kept: the reference keeps them too (see ``dedup``).

    The greedy order and feasibility tests are identical to
    ``ProjectionsThroughEMS``, so for continuous inputs (unique argmin) the
    output matches it element-wise -- see ``scripts/test_ems_vectorized.py``.

    Args:
        max_ems: ``None`` (default) runs the exact algorithm -- step 5 compacts
            the EMS buffer to the live-region count, so E stays small without
            dropping anything (best speed *and* exact parity at typical sizes).
            Set an int to additionally hard-cap the EMS budget per batch by
            pruning the smallest-volume regions (lossy; only needed if the live
            count itself becomes very large).
        eps: overlap tolerance, matching ``ProjectionsThroughEMS`` (1e-3).
        dedup: merge duplicate EMS (default ``False``). NOT exact: it was on before and made
            ~1 in 512 rows differ from the reference (N=16: 1, N=32: 3 on the repro batch), for two reasons.
            (1) The merge key is rounded to 1e-6, so it merged free spaces that are close but not equal; their
            bounds differ, so candidates and splits differ. (2) The reference never dedups and splits only the
            *chosen* EMS, so an exact twin of the chosen EMS stays whole there; dropping it up front removes
            candidates the reference still has, from the next step on. Only enable it when approximate results
            are acceptable and E is the bottleneck.
    """

    # 8 corner anchors: per axis, False -> EMS low corner, True -> EMS high
    # corner (ems_max - dim). Ordering matches the original ``selector``.
    _SEL = torch.tensor(
        [[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)],
        dtype=torch.bool,
    )  # (8, 3)

    def __init__(self, max_ems: int = None, eps: float = 1e-3, dedup: bool = False):
        self.max_ems = max_ems
        self.eps = eps
        self.dedup = dedup

    def satisfy_inpainting_constraints(self, constraint, centroid_candidate):
        return True

    def _dedup_and_compact_ems(self, ems_min, ems_max, ems_valid):
        """
        Compact the padded EMS buffer (dead slots dropped, creation order kept). Only when ``self.dedup`` is set:
        also collapse (near-)identical EMS regions, which is NOT exact (see the class docstring). In that mode,
        collapse byte-identical (duplicate) EMS regions *per batch* with
        ``torch.unique``, then compact the padded ``(B, E, 3)`` buffers down to
        the tightest width that still holds every unique, live region (or
        ``max_ems`` of them when pruning is on).

        Two EMS with the same (min, max) generate the same 8 candidate corners
        and the same fit/overlap results, so the argmin -- and therefore the
        greedy placement -- is unchanged when only one representative is kept.
        The payoff is that the per-step candidate tensors ``(B, N, E, 8, .)``
        shrink with E, which is the dimension that dominates cost and memory.

        Implications wired through the rest of the loop:
          * ``ems_valid`` is the single source of truth for "live" EMS; candidate
            generation already masks on it, so dedup'd regions stop producing
            candidates immediately.
          * E (``ems_*.shape[1]``) is rebuilt every step from this compaction,
            so the buffers never accumulate dead/duplicate columns.
          * the chosen-EMS gather/split next step indexes into this compacted,
            duplicate-free buffer.
        """
        B, E, _ = ems_min.shape
        device = ems_min.device

        # Quantise corners to 1e-6 (matches the algorithm's fit tolerance) so
        # float round-off can't hide duplicates, and prepend the batch index so
        # identical boxes in *different* batches are never merged together.
        key = torch.cat([ems_min, ems_max], dim=-1)                  # (B,E,6)
        keyq = torch.round(key * 1e6).to(torch.long)                 # (B,E,6)
        bid = torch.arange(B, device=device)[:, None].expand(B, E)   # (B,E)
        aug = torch.cat([bid.reshape(-1, 1), keyq.reshape(-1, 6)], dim=1)  # (B*E,7)

        # Dead/padding slots never survive dedup (the keep-rule below requires a
        # live slot), and they only inflate the lexicographic `torch.unique` sort.
        # So group ONLY the live rows -- bit-identical keep-mask, far fewer rows.
        flat_valid = ems_valid.reshape(-1)                           # (B*E,)
        BIG = B * E + 1
        keep = torch.zeros(B * E, dtype=torch.bool, device=device)
        live_pos = flat_valid.nonzero(as_tuple=True)[0]              # ascending orig indices
        if not self.dedup:
            keep[live_pos] = True                                    # exact: keep every live slot, merge nothing
        elif live_pos.numel() > 0:
            # Group identical (batch, box) rows among the live slots only.
            _, inv = torch.unique(aug[live_pos], dim=0, return_inverse=True)  # (L,)
            L = live_pos.numel()
            # per group, the lowest original index among its live members.
            group_min = torch.full((L,), BIG, device=device, dtype=torch.long)
            group_min = group_min.scatter_reduce(
                0, inv, live_pos, reduce="amin", include_self=True
            )
            keep[live_pos] = live_pos == group_min[inv]
        ems_valid = keep.reshape(B, E)

        # Compact the buffer. Crucially, on the exact path we keep survivors in
        # their *original column order*: argmin tie-breaking over equidistant
        # candidates depends on EMS ordering, so reordering would silently
        # diverge from the reference list-order algorithm (float32 ties do occur
        # across a batch and then cascade through the greedy loop).
        idx_row = torch.arange(E, device=device)[None, :].expand(B, E)
        if self.max_ems is None:
            # K = max #live across the batch -> no live region is ever dropped.
            K = int(ems_valid.sum(dim=1).max().clamp(min=1).item())
            # live regions sort to the front keeping their order; dead ones go
            # to the back and fall off when we slice to K.
            order_key = torch.where(ems_valid, idx_row, idx_row + E)
            perm = order_key.argsort(dim=1, stable=True)[:, :K]
        else:
            # budget-bounded (lossy): keep the K largest-volume live regions.
            K = min(self.max_ems, E)
            vol = (ems_max - ems_min).clamp(min=0).prod(dim=-1)      # (B,E)
            score = torch.where(ems_valid, vol, vol.new_full((), -1.0))
            perm = score.topk(K, dim=1).indices                     # (B,K)
        p3 = perm[..., None].expand(-1, -1, 3)
        ems_min = ems_min.gather(1, p3)
        ems_max = ems_max.gather(1, p3)
        ems_valid = ems_valid.gather(1, perm)
        return ems_min, ems_max, ems_valid

    def project_cuboids_2(
        self,
        Centroids: torch.Tensor,
        Dimensions: torch.Tensor,
        constraints: dict = None,
    ):
        if not isinstance(Centroids, torch.Tensor):
            Centroids = torch.as_tensor(Centroids)
        if not isinstance(Dimensions, torch.Tensor):
            Dimensions = torch.as_tensor(Dimensions)

        device = Centroids.device
        dtype = torch.promote_types(Centroids.dtype, Dimensions.dtype)
        cents = Centroids.to(dtype)
        dims = Dimensions.to(dtype)

        B, N, _ = cents.shape
        eps = self.eps
        INF = torch.tensor(1e18, device=device, dtype=dtype)
        sel = self._SEL.to(device).view(1, 1, 1, 8, 3)  # (1,1,1,8,3)
        bidx = torch.arange(B, device=device)

        fixed_centroids = torch.zeros_like(cents)
        placed_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
        placed_min = torch.zeros((B, N, 3), device=device, dtype=dtype)
        placed_max = torch.zeros((B, N, 3), device=device, dtype=dtype)

        # EMS list starts as the unit cube for every batch.
        ems_min = torch.zeros((B, 1, 3), device=device, dtype=dtype)
        ems_max = torch.ones((B, 1, 3), device=device, dtype=dtype)
        ems_valid = torch.ones((B, 1), dtype=torch.bool, device=device)

        for _step in range(N):
            E = ems_min.shape[1]

            # ---- candidate min/max/centroid corners: (B, N, E, 8, 3) --------
            base_low = ems_min[:, None, :, :]               # (B,1,E,3)
            base_high = ems_max[:, None, :, :] - dims[:, :, None, :]  # (B,N,E,3)
            # broadcast low/high through the 8 corner selector
            min_c = torch.where(
                sel, base_high[..., None, :], base_low[..., None, :]
            )                                               # (B,N,E,8,3)
            max_c = min_c + dims[:, :, None, None, :]        # (B,N,E,8,3)
            cand_cent = (min_c + max_c) / 2

            # ---- feasibility masks -----------------------------------------
            # (1) fits inside the EMS (per item/EMS), EMS live, item not placed
            span = ems_max - ems_min                         # (B,E,3)
            fit = (span[:, None, :, :] + 1e-6 >= dims[:, :, None, :]).all(-1)
            fit = fit & ems_valid[:, None, :] & (~placed_mask)[:, :, None]
            fit8 = fit[..., None]                            # (B,N,E,1)

            # (2) inside the [0,1] container
            inside = (min_c >= -1e-6).all(-1) & (max_c <= 1.001).all(-1)

            # (3) no overlap with any placed box. Compact the placed-box axis from
            #     N down to P = max #placed so far: early/mid steps place far fewer
            #     than N boxes, and the overlap test is an OR over that set (which
            #     is order-independent), so this shrinks the (B,N,E,8,P) tensor
            #     while staying bit-identical to checking all N slots.
            P = int(placed_mask.sum(dim=1).max().item())
            if P == 0:
                overlap_any = torch.zeros((B, N, E, 8), dtype=torch.bool, device=device)
            else:
                col = torch.arange(N, device=device)[None, :].expand(B, N)
                # gather the (up to) P placed slots per row, padding indices with N
                pidx = torch.where(placed_mask, col, N).sort(dim=1).values[:, :P]  # (B,P)
                pv = pidx < N                                                       # real vs padding
                g3 = pidx.clamp(max=N - 1)[..., None].expand(B, P, 3)
                pmn = placed_min.gather(1, g3)                                      # (B,P,3)
                pmx = placed_max.gather(1, g3)
                pmin = pmn[:, None, None, None, :, :]         # (B,1,1,1,P,3)
                pmax = pmx[:, None, None, None, :, :]
                cmin = min_c[..., None, :]                    # (B,N,E,8,1,3)
                cmax = max_c[..., None, :]
                ov = ((cmin < (pmax - eps)) & (cmax > (pmin + eps))).all(-1)
                ov = ov & pv[:, None, None, None, :]          # (B,N,E,8,P)
                overlap_any = ov.any(-1)                      # (B,N,E,8)

            feasible = fit8 & inside & (~overlap_any)        # (B,N,E,8)

            # ---- pick closest feasible candidate per batch -----------------
            # Bit-exact parity with ProjectionsThroughEMS only requires the *winner*
            # to match the reference's CPU ``linalg.norm`` + first-index tie order.
            # GPU float reductions can only disagree on candidates that are tied (or
            # within a few ULP) for the minimum distance. So we rank on GPU and ship
            # ONLY the tiny per-row "near-minimum cluster" to CPU for an exact
            # tie-break; rows whose minimum is unique (the common case) are already
            # exact from the GPU argmin and never leave the device.
            diff_gpu = cand_cent - cents[:, :, None, None, :]      # (B,N,E,8,3)
            dist = torch.linalg.norm(diff_gpu, dim=-1)            # (B,N,E,8) GPU
            dist = torch.where(feasible, dist, INF)
            M = N * E * 8
            flatD = dist.reshape(B, M)
            best = flatD.argmin(dim=1)                            # exact for unique-min rows
            gpu_min = flatD.gather(1, best[:, None]).squeeze(1)   # (B,)
            placed_now = gpu_min < (INF / 2)

            # candidates within TIE_TOL of the GPU min: provably contains the
            # reference winner (GPU vs CPU distances differ by <= a few ULP, and
            # TIE_TOL >> ULP yet << real grid gaps), plus any exact-tie co-winners.
            TIE_TOL = 1e-5
            near = flatD <= (gpu_min[:, None] + TIE_TOL)          # (B,M)
            amb = (near.sum(dim=1) > 1) & placed_now             # rows needing exact resolve
            if bool(amb.any()):
                rows = bidx[amb]                                  # (A,) -- tiny
                A = rows.numel()
                Kmax = int(near[rows].sum(dim=1).max().item())
                grid = torch.arange(M, device=device)[None, :].expand(A, M)
                # ascending flat indices of the cluster, padded with M
                near_idx = torch.where(near[rows], grid, M).sort(dim=1).values[:, :Kmax]
                gather_idx = near_idx.clamp(max=M - 1)[..., None].expand(A, Kmax, 3)
                cl = diff_gpu.reshape(B, M, 3)[rows].gather(1, gather_idx).cpu()
                dist_cpu = torch.linalg.norm(cl, dim=-1)         # (A,Kmax) exact CPU
                dist_cpu[(near_idx == M).cpu()] = float("inf")    # ignore padding
                # argmin first-index == lowest flat index on exact ties (idx sorted)
                win = dist_cpu.argmin(dim=1)
                best_amb = near_idx.cpu().gather(1, win[:, None]).squeeze(1).to(device)
                best = best.clone()
                best[rows] = best_amb

            EK = E * 8
            n_idx = best // EK
            rem = best % EK
            e_idx = rem // 8
            # (corner index k = rem % 8 is implicit in the gathers below)

            chosen_cent = cand_cent[bidx, n_idx, e_idx, rem % 8]   # (B,3)
            chosen_min = min_c[bidx, n_idx, e_idx, rem % 8]
            chosen_max = max_c[bidx, n_idx, e_idx, rem % 8]
            chosen_ems_min = ems_min[bidx, e_idx]                  # (B,3)
            chosen_ems_max = ems_max[bidx, e_idx]

            # ---- commit placement (only rows that placed this step) --------
            wb = bidx[placed_now]
            wn = n_idx[placed_now]
            fixed_centroids[wb, wn] = chosen_cent[placed_now]
            placed_mask[wb, wn] = True
            placed_min[wb, wn] = chosen_min[placed_now]
            placed_max[wb, wn] = chosen_max[placed_now]

            # deactivate the chosen EMS for rows that placed
            deact = torch.zeros_like(ems_valid)
            deact[bidx, e_idx] = placed_now
            ems_valid = ems_valid & ~deact

            # ---- split the chosen EMS into up to 6 children ----------------
            child_min, child_max, child_val = [], [], []
            for axis in range(3):
                # below the placed box along this axis
                cmn = chosen_ems_min.clone()
                cmx = chosen_ems_max.clone()
                cmx[:, axis] = chosen_min[:, axis]
                v = (chosen_min[:, axis] > chosen_ems_min[:, axis] + 1e-9) & (
                    (cmx - cmn) > 1e-6
                ).all(-1)
                child_min.append(cmn); child_max.append(cmx); child_val.append(v)
                # above the placed box along this axis
                cmn2 = chosen_ems_min.clone()
                cmx2 = chosen_ems_max.clone()
                cmn2[:, axis] = chosen_max[:, axis]
                v2 = (chosen_max[:, axis] < chosen_ems_max[:, axis] - 1e-9) & (
                    (cmx2 - cmn2) > 1e-6
                ).all(-1)
                child_min.append(cmn2); child_max.append(cmx2); child_val.append(v2)

            child_min = torch.stack(child_min, dim=1)        # (B,6,3)
            child_max = torch.stack(child_max, dim=1)
            child_val = torch.stack(child_val, dim=1) & placed_now[:, None]

            ems_min = torch.cat([ems_min, child_min], dim=1)
            ems_max = torch.cat([ems_max, child_max], dim=1)
            ems_valid = torch.cat([ems_valid, child_val], dim=1)

            # ---- dedup identical EMS + compact the padded buffer -----------
            # Splitting only ever cuts the *chosen* EMS, so children from
            # different steps (or different axes touching a shared face) can be
            # byte-identical to each other or to existing regions. Duplicates
            # produce identical candidates -> pure wasted compute/memory in the
            # (B, N, E, 8, .) tensors. Collapse them and shrink E.
            ems_min, ems_max, ems_valid = self._dedup_and_compact_ems(
                ems_min, ems_max, ems_valid
            )

            # every batch row still with live EMS *and* unplaced items will keep
            # going; rows with no feasible candidate simply place nothing and
            # are stable thereafter (state cannot change), matching the original
            # "no feasible / no EMS -> remaining items unplaced" behaviour.
            if not (ems_valid.any(dim=1) & (~placed_mask).any(dim=1)).any():
                break

        # unplaced items -> -1, exactly like ProjectionsThroughEMS
        fixed_centroids[~placed_mask] = -1.0
        return fixed_centroids, placed_mask


class ProjectionsThroughPointsAllCorners:
    def __init__(self, method="CP"):
        self.method = method

    def compute_feasibility_masks(
        self,
        cuboids: torch.Tensor,  # (BS, seq_len, 8, 3)
        placed_cuboids: torch.Tensor,  # (BS, seq_len, 8, 3)
        placed_mask: torch.Tensor,  # (BS, seq_len)
        corner_points: torch.Tensor,  # (BS, N_cp, 3)
        container_tol: float = 1e-4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Now considers all 8 cuboid corners.

        Returns:
            feasibility_mask: (BS, N_cp, seq_len, 8)
            overlap_mask: (BS, N_cp, seq_len, 8)
            outside_container_mask: (BS, N_cp, seq_len, 8)
        """
        BS, seq_len, _, _ = cuboids.shape
        N_cp = corner_points.shape[1]
        device = cuboids.device

        # AABB of each cuboid
        cuboid_min = cuboids.min(dim=2).values  # (BS, seq_len, 3)
        cuboid_max = cuboids.max(dim=2).values  # (BS, seq_len, 3)
        dimensions = cuboid_max - cuboid_min  # (BS, seq_len, 3)

        # Get each cuboid corner position: (BS, seq_len, 8, 3)
        # Compute shift vectors so that each cuboid-corner aligns with each corner_point:
        # shift_vectors: (BS, N_cp, seq_len, 8, 3)
        # corner_points[:, :, None, None, :] -> (BS, N_cp, 1, 1, 3)
        # cuboids[:, None, :, :, :] -> (BS, 1, seq_len, 8, 3)
        shift_vectors = corner_points[:, :, None, None, :] - cuboids[:, None, :, :, :]

        # Shifted AABB for each choice of cuboid corner -> (BS, N_cp, seq_len, 8, 3)
        shifted_min = cuboid_min[:, None, :, None, :] + shift_vectors
        shifted_max = shifted_min + dimensions[:, None, :, None, :]

        # Bounds check -> (BS, N_cp, seq_len, 8)
        inside_min = shifted_min >= (0.0 - container_tol)
        inside_max = shifted_max <= (1.0 + container_tol)
        inside_bounds = inside_min & inside_max
        outside_container_mask = inside_bounds.all(
            dim=-1
        )  # True if inside for x,y,z axes

        # Prepare placed cuboids (gather valid ones per batch) - keep on same device
        BS_p, N, _, _ = placed_cuboids.shape
        num_valid = placed_mask.sum(dim=1)  # (BS,)
        max_valid = int(num_valid.max().item())
        device = placed_cuboids.device

        if max_valid == 0:
            # Nothing placed yet: trivially no-overlap with placed set
            overlap_mask = torch.ones(
                (BS, N_cp, seq_len, 8), dtype=torch.bool, device=device
            )
            feasibility_mask = overlap_mask & outside_container_mask
            return feasibility_mask, overlap_mask, outside_container_mask

        placed_cuboids_only = torch.zeros(
            (BS, max_valid, 8, 3), device=device, dtype=placed_cuboids.dtype
        )
        for b in range(BS):
            valid = placed_mask[b]  # (N,)
            selected = placed_cuboids[b][valid]  # (num_valid_b, 8, 3)
            if selected.shape[0] > 0:
                placed_cuboids_only[b, : selected.shape[0]] = selected

        # AABB of placed cuboids -> (BS, max_valid, 3)
        placed_min = placed_cuboids_only.min(dim=2).values  # (BS, max_valid, 3)
        placed_max = placed_cuboids_only.max(dim=2).values  # (BS, max_valid, 3)

        # Broadcast shapes:
        # shifted_min: (BS, N_cp, seq_len, 8, 3) -> make (BS, 1, N_cp, seq_len, 8, 3)
        shifted_min_b = shifted_min.unsqueeze(1)
        shifted_max_b = shifted_max.unsqueeze(1)
        # placed_min: (BS, max_valid, 3) -> (BS, max_valid, 1, 1, 1, 3)
        placed_min_b = placed_min[:, :, None, None, None, :]
        placed_max_b = placed_max[:, :, None, None, None, :]

        # Separation check per axis, then combine correctly across axes:
        # sep_x means separated along x axis
        sep_x = (shifted_max_b[..., 0] <= placed_min_b[..., 0]) | (
            shifted_min_b[..., 0] >= placed_max_b[..., 0]
        )
        sep_y = (shifted_max_b[..., 1] <= placed_min_b[..., 1]) | (
            shifted_min_b[..., 1] >= placed_max_b[..., 1]
        )
        sep_z = (shifted_max_b[..., 2] <= placed_min_b[..., 2]) | (
            shifted_min_b[..., 2] >= placed_max_b[..., 2]
        )

        # non-overlap with a specific placed cuboid if separated along any axis
        no_overlap_per_placed = (
            sep_x | sep_y | sep_z
        )  # (BS, max_valid, N_cp, seq_len, 8)

        # For a candidate to be non-overlapping with ALL placed cuboids, it must be non-overlapping for each placed cuboid
        overlap_mask = no_overlap_per_placed.all(dim=1)  # (BS, N_cp, seq_len, 8)

        # Final feasibility
        feasibility_mask = (
            overlap_mask & outside_container_mask
        )  # (BS, N_cp, seq_len, 8)

        return feasibility_mask, overlap_mask, outside_container_mask

    def generate_new_extreme_points(
        self,
        BS: int,
        device: torch.device,
        batch_indices: torch.Tensor,
        translated_cuboids: torch.Tensor,  # (valid_BS, 8, 3)
        corner_points: torch.Tensor,  # (BS, N_cp, 3)
    ) -> torch.Tensor:
        valid_BS = translated_cuboids.shape[0]

        min_xyz, _ = translated_cuboids.min(dim=1)  # (valid_BS, 3)
        max_xyz, _ = translated_cuboids.max(dim=1)  # (valid_BS, 3)

        extreme_points = torch.stack(
            [
                torch.stack([max_xyz[:, 0], min_xyz[:, 1], min_xyz[:, 2]], dim=-1),
                torch.stack([min_xyz[:, 0], max_xyz[:, 1], min_xyz[:, 2]], dim=-1),
                torch.stack([min_xyz[:, 0], min_xyz[:, 1], max_xyz[:, 2]], dim=-1),
            ],
            dim=1,
        )  # (valid_BS, 3, 3)

        new_extreme_points = torch.zeros(BS, 3, 3, device=device)
        new_extreme_points[batch_indices] = extreme_points
        updated_corner_points = torch.cat([corner_points, new_extreme_points], dim=1)
        return updated_corner_points

    def generate_new_corner_points(
        self,
        BS: int,
        device: torch.device,
        batch_indices: torch.Tensor,
        translated_cuboids: torch.Tensor,
        corner_points: torch.Tensor,
    ) -> torch.Tensor:
        """
        Appends the 8 corners of translated_cuboids for each placed cuboid.
        """
        new_corner_points = torch.zeros(
            BS, 8, 3, device=device, dtype=translated_cuboids.dtype
        )
        new_corner_points[batch_indices] = translated_cuboids
        updated_corner_points = torch.cat([corner_points, new_corner_points], dim=1)
        return updated_corner_points

    def place_best_cuboids_per_batch(
        self,
        cuboids: torch.Tensor,  # (BS, seq_len, 8, 3)
        placed_cuboids: torch.Tensor,  # (BS, seq_len, 8, 3)
        placed_mask: torch.Tensor,  # (BS, seq_len)
        corner_points: torch.Tensor,  # (BS, N_cp, 3)
        dists: torch.Tensor,  # (BS, N_cp, seq_len, 8)
        overlap_mask: torch.Tensor,  # (BS, N_cp, seq_len, 8) -> use feasibility mask here
        inpaint_constraints={},
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select best triple (corner_point, cuboid, cuboid_corner) by minimum distance,
        subject to overlap/feasibility mask (which must be True).
        """
        BS, N_cp, seq_len, n_corners = dists.shape
        device = cuboids.device

        # Mask invalid placements (feasible==False) -> set distance to inf
        valid_dists = dists.masked_fill(
            ~overlap_mask, float("inf")
        )  # (BS, N_cp, seq_len, 8)

        # Flatten per batch
        valid_dists_flat = valid_dists.view(BS, -1)  # (BS, N_cp*seq_len*8)
        min_dists, min_indices = valid_dists_flat.min(dim=-1)  # (BS,)

        # Decode indices
        denom = seq_len * n_corners
        cp_idx = min_indices // denom
        rem = min_indices % denom
        cuboid_idx = rem // n_corners
        corner_idx = rem % n_corners

        batch_range = torch.arange(BS, device=device)

        # Keep only batches with a valid placement
        valid_batch_mask = min_dists != float("inf")
        batch_indices = batch_range[valid_batch_mask]
        if batch_indices.numel() == 0:
            return placed_cuboids, placed_mask, corner_points

        cp_idx = cp_idx[valid_batch_mask]
        cuboid_idx = cuboid_idx[valid_batch_mask]
        corner_idx = corner_idx[valid_batch_mask]

        # Select cuboids and the specific corner that will be aligned
        selected_cuboids = cuboids[batch_indices, cuboid_idx, :, :]  # (valid_BS, 8, 3)
        # selected corner positions in original cuboid coordinates:
        selected_corner_positions = cuboids[
            batch_indices, cuboid_idx, corner_idx, :
        ]  # (valid_BS, 3)
        # target corner points to align to:
        selected_target_points = corner_points[
            batch_indices, cp_idx, :
        ]  # (valid_BS, 3)

        # Compute shifts that will align the selected cuboid-corner to the chosen corner point
        shifts = selected_target_points - selected_corner_positions  # (valid_BS, 3)

        # Translate full cuboid
        translated_cuboids = selected_cuboids + shifts[:, None, :]  # (valid_BS, 8, 3)

        # Update placed_cuboids and placed_mask
        placed_cuboids[batch_indices, cuboid_idx] = translated_cuboids
        placed_mask[batch_indices, cuboid_idx] = True

        # Update corner points
        if self.method == "CP":
            updated_corner_points = self.generate_new_corner_points(
                BS, device, batch_indices, translated_cuboids, corner_points
            )
        elif self.method == "EP":
            updated_corner_points = self.generate_new_extreme_points(
                BS, device, batch_indices, translated_cuboids, corner_points
            )
        else:
            updated_corner_points = corner_points

        return placed_cuboids, placed_mask, updated_corner_points

    def project_cuboids_2(
        self,
        centroids: torch.Tensor,
        dimensions: torch.Tensor,
        inpaint_constraints: dict,
    ):
        """
        Main loop — now uses ALL 8 corners when computing distances and feasibility.
        """
        # convert_to_vertices / convert_to_centroids_dims assumed available globally
        cuboids = convert_to_vertices(centroids, dimensions)  # (BS, seq_len, 8, 3)
        BS, seq_len, _, _ = cuboids.shape
        orig_device = cuboids.device
        cuboids = cuboids.to("cpu")
        device = cuboids.device

        placed_mask = torch.zeros(BS, seq_len, dtype=torch.bool, device=device)
        placed_cuboids = torch.full_like(cuboids, fill_value=-1.0, device=device)
        corner_points = torch.zeros(BS, 1, 3, device=device, dtype=cuboids.dtype)

        for step in range(seq_len):
            # Mask for unplaced cuboids
            unplaced_mask = ~placed_mask  # (BS, seq_len)

            # compute distances between each corner_point and every cuboid corner:
            # cuboids: (BS, seq_len, 8, 3)
            # want dists: (BS, N_cp, seq_len, 8)
            cp_exp = corner_points[:, :, None, None, :]  # (BS, N_cp, 1, 1, 3)
            cub_corner_exp = cuboids[:, None, :, :, :]  # (BS, 1, seq_len, 8, 3)
            # subtract -> (BS, N_cp, seq_len, 8, 3)
            diff = cp_exp - cub_corner_exp
            dists = torch.norm(diff, dim=-1)  # (BS, N_cp, seq_len, 8)

            # Invalidate distances for already placed cuboids by setting to inf:
            # placed_mask: (BS, seq_len) -> expand to (BS, 1, seq_len, 1)
            already_placed = placed_mask[:, None, :, None]
            dists = dists.masked_fill(already_placed, float("inf"))

            # Compute feasibility masks (which now include 8 corners dimension)
            feasibility_mask, overlap_mask, container_mask = (
                self.compute_feasibility_masks(
                    cuboids, placed_cuboids, placed_mask, corner_points
                )
            )  # (BS, N_cp, seq_len, 8) each

            # Combine feasibility with distance mask: only feasible ones remain
            # Place best cuboid per batch
            placed_cuboids, placed_mask, corner_points = (
                self.place_best_cuboids_per_batch(
                    cuboids=cuboids,
                    placed_cuboids=placed_cuboids,
                    placed_mask=placed_mask,
                    corner_points=corner_points,
                    dists=dists,
                    overlap_mask=feasibility_mask,
                    inpaint_constraints=inpaint_constraints,
                )
            )

        projected_centroids, _ = convert_to_centroids_dims(placed_cuboids)
        return projected_centroids.to(orig_device), placed_mask.to(orig_device)

    def satisfy_inpainting_constraints(
        self, constraint, centroid: torch.Tensor
    ) -> bool:
        dim_map = {"x": 0, "y": 1, "z": 2}
        for axis, value in constraint.items():
            idx = dim_map[axis]
            if not torch.isclose(
                centroid[idx],
                torch.tensor(value, dtype=centroid.dtype, device=centroid.device),
                atol=1e-4,
            ):
                return False
        return True



def main_points():
    # Dummy test values
    BS = 1024
    seq_len = 32
    device = torch.device("cpu")

    # Random centroids and dimensions in [0.1, 0.8]
    centroids = torch.rand(BS, seq_len, 3, device=device) * 0.7 + 0.1
    dimensions = torch.rand(BS, seq_len, 3, device=device) * 0.3 + 0.1

    # No constraints for testing
    inpaint_constraints = {}

    projector = ProjectionsThroughPointsAllCorners(method="CP")
    import time

    start_time = time.time()
    projected_centroids, placed_mask = projector.project_cuboids_2(
        centroids, dimensions, inpaint_constraints
    )
    end_time = time.time()
    print("Time taken is ", (end_time - start_time))


def main_EMS():
    # Dummy test values
    BS = 64
    seq_len = 32
    device = torch.device("cpu")

    # Random centroids and dimensions in [0.1, 0.8]
    Centroids = torch.rand(BS, seq_len, 3, device=device) * 0.7 + 0.1
    Dimensions = torch.rand(BS, seq_len, 3, device=device) * 0.3 + 0.1

    # No constraints for testing
    constraints = {}

    # Instantiate and run
    projector = ProjectionsThroughEMS()
    # import time
    # start_time = time.time()
    fixed_centroids, placed_masks = projector.project_cuboids_2(
        Centroids, Dimensions, constraints
    )
    # end_time = time.time()
    # print("Time taken is ", (end_time - start_time))
    print("Fixed centroids:\n", fixed_centroids)
    print("Placed masks:\n", placed_masks)


def main_project_downwards():
    BS = 64
    seq_len = 16
    device = torch.device("cpu")

    # Random centroids and dimensions in [0.1, 0.8]
    Centroids = torch.rand(BS, seq_len, 3, device=device) * 0.7 + 0.1
    Dimensions = torch.rand(BS, seq_len, 3, device=device) * 0.3 + 0.1
    placed_mask = torch.ones(BS, seq_len, dtype=torch.bool, device=Centroids.device)
    new_centroids,placed_mask = resolve_support_and_project(
        Centroids, Dimensions,placed_mask, xy_overlap_tolerance=0.1
    )
    import ipdb


    ipdb.set_trace()
    plot_cuboids_pretty_plotly(
        new_centroids[0].cpu().numpy(), Dimensions[0].cpu().numpy()
    )


_EMS_CUDA_EXT = None


def _load_ems_cuda():
    """JIT-build (once) the CUDA extension in ``inference/cuda``; --fmad=false is required for parity."""
    global _EMS_CUDA_EXT
    if _EMS_CUDA_EXT is None:
        import os
        from torch.utils.cpp_extension import load

        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda")
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        _EMS_CUDA_EXT = load(
            name="bpp_ems_cuda",
            sources=[os.path.join(src, f) for f in ("ems_binding.cpp", "ems_project.cu", "ems_stabilize.cu", "ca_free.cu")],
            extra_cuda_cflags=["-O3", "--fmad=false"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _EMS_CUDA_EXT


def stabilize_cuda(centroids, dims, placed_mask, max_iters=5, support_threshold=0.6, xy_overlap_tolerance=0.05,
                   immovable=None):
    """GPU version of ``pipeline.stabilize``: returns (centroids, placed, support, discard).

    Equal to the torch implementation, including its batch-level stopping rule: the loop there ends only
    when no row of the batch is unstable, so every row is evaluated at that same round K.  The kernel
    records all rounds; K is picked here with tiny device ops (no host sync).
    ``immovable`` (B, N) bool: constraint-aware variant - those cuboids are never moved or removed, and a
    row whose immovable cuboid ends up below the support threshold is flagged in ``discard``.
    """
    placed_mask = placed_mask.bool().contiguous()
    imm = torch.zeros_like(placed_mask) if immovable is None else (immovable.bool() & placed_mask).contiguous()
    Cs, Ps, Ss, U = _load_ems_cuda().stabilize(
        centroids.contiguous(), dims.contiguous(), placed_mask, imm,
        int(max_iters), float(xy_overlap_tolerance), float(support_threshold)
    )
    any_unstable = U[:, :max_iters].any(dim=0)  # (iters,)
    stop = torch.cat([~any_unstable, torch.ones(1, dtype=torch.bool, device=U.device)])
    K = stop.to(torch.int8).argmax().view(1)  # first round with nothing unstable (or max_iters)
    pick = lambda x: torch.index_select(x, 1, K).squeeze(1)
    sup = pick(Ss)
    discard = (imm & (sup < support_threshold)).any(dim=1)
    return pick(Cs), pick(Ps), sup, discard


def ca_free_cuda(cents, dims, fixed, placed, ems_min, ems_max, ems_n):
    """Free phase of constraint-aware P_C on the GPU (float64 tensors, see cuda/ca_free.cu)."""
    return _load_ems_cuda().ca_free(cents, dims, fixed, placed, ems_min, ems_max, ems_n)


class ProjectionsThroughEMSCuda:
    """GPU drop-in for ``ProjectionsThroughEMS.project_cuboids_2`` (plain P_C, bit-exact, float32).

    One kernel launch handles every row (instance x candidate); rows are independent. Rows whose
    free-space list overflows the kernel's shared-memory cap are recomputed with the vectorized
    implementation, and non-float32 / non-CUDA input falls back to it entirely.
    """

    def project_cuboids_2(self, Centroids, Dimensions, constraints):
        # like the reference, `constraints` is ignored here (hard rules go through ca_projection)
        if not isinstance(Centroids, torch.Tensor):
            Centroids = torch.as_tensor(Centroids)
        if not isinstance(Dimensions, torch.Tensor):
            Dimensions = torch.as_tensor(Dimensions)
        dtype = torch.promote_types(Centroids.dtype, Dimensions.dtype)
        if dtype != torch.float32 or not torch.cuda.is_available() or Centroids.shape[1] > 64:
            return ProjectionsThroughEMSVectorized().project_cuboids_2(Centroids, Dimensions, constraints)
        orig_device = Centroids.device
        c = Centroids.to("cuda", torch.float32).contiguous()
        d = Dimensions.to("cuda", torch.float32).contiguous()
        out, placed, overflow = _load_ems_cuda().ems_project(c, d)
        bad = overflow.nonzero().flatten()
        if bad.numel():
            fc, fm = ProjectionsThroughEMSVectorized().project_cuboids_2(c[bad], d[bad], constraints)
            out[bad] = fc.to(out.device)
            placed[bad] = fm.to(placed.device)
        return out.to(orig_device), placed.to(orig_device)


if __name__ == "__main__":
    main_EMS()
