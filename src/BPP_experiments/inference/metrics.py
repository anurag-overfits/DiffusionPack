import torch

####################################################
# METRICS for evaluating the configurations
#####################################################

import torch

def select_best_configurations(
    support_metric,
    packing_density,
    cost_metric=None,
    placed_mask=None,
    support_threshold=0.6,
    num_packings=32
):
    """
    Selects the best configuration based on the provided metrics list.
    Args:
        support_metric: (BS, seq_len): percentage of bottom area supported by each cuboid
        packing_density: (BS): density with respect to the maximum envelope.
        cost_metric: (BS): costs of the particular cost function trying to minimize
        placed_mask: (BS, seq_len): boolean tensor where True means cuboid is placed
        support_threshold: (float): minimum required support ratio for stability
        num_packings: (int): number of configurations to return
    Returns:
        top_indices: indices of the best configurations
        stable_packing_found: whether any stable configurations were found
    """
    stable_packing_found = True
    BS, seq_len = support_metric.shape

    # If placed_mask not given, assume all are placed
    if placed_mask is None:
        placed_mask = torch.ones_like(support_metric, dtype=torch.bool)

    # Mask out unplaced cuboids by setting their support below threshold artificially
    masked_support = torch.where(placed_mask, support_metric, torch.zeros_like(support_metric))

    # Config is stable if all placed cuboids meet the support threshold
    # (ignore unplaced cuboids)
    supported_mask = torch.all(
        torch.logical_or(~placed_mask, masked_support >= support_threshold),
        dim=1
    )

    support_indices = torch.nonzero(supported_mask, as_tuple=False).view(-1)

    # If no configs meet threshold, fallback to top ones with highest total support (only placed ones)
    if support_indices.numel() == 0:
        masked_support = torch.where(placed_mask, support_metric, torch.zeros_like(support_metric))
        total_support = torch.sum(masked_support, dim=1)
        _, top_indices = torch.topk(total_support, k=min(num_packings, total_support.shape[0]), largest=True)
        support_indices = top_indices
        stable_packing_found = False

    topk = min(num_packings, support_indices.shape[0])

    # Select the best among stable ones
    if cost_metric is not None:
        cost_selected = cost_metric[support_indices]
        # Return the indices with lowest cost
        top_relative_indices = torch.topk(cost_selected, k=topk, largest=True, sorted=True).indices
    else:
        packing_density_selected = packing_density[support_indices]
        # Return the indices with highest packing density
        top_relative_indices = torch.topk(packing_density_selected, k=topk, largest=True, sorted=True).indices

    top_indices = support_indices[top_relative_indices]
    return top_indices.tolist(), stable_packing_found



class PackingMetrics:
    def __init__(self):
        pass

    def calculate_items_placed(self,placed_mask):
        """
        Args: 
            placed_mask (torch.Tensor): A tensor of shape BS,seq_len
        Output: 
            num_placed (torch.Tensor): A tensor of shape BS,
            num_placed is the number of placed cuboids in that batch
        """
        return placed_mask.sum(dim=1)
            

    def calculate_overlap_metric(self, centroids, dimensions):
        """
        Calculate the overlap metric between 3D bounding boxes defined by their centroids and dimensions.
        Args:
            centroids (torch.Tensor): A tensor of shape (BS, horizon, 3) representing the centroids 
                of the bounding boxes. Each centroid is a 3D coordinate (x, y, z).
            dimensions (torch.Tensor): A tensor of shape (BS, horizon, 3) representing the dimensions 
                (width, height, depth) of the bounding boxes.
        Returns:
            tuple:
                - total_cost (torch.Tensor): A tensor of shape (BS, horizon) representing the total 
                  overlap volume for each bounding box with all other boxes in the same batch.
                - normalized_cost (torch.Tensor): A tensor of shape (BS, horizon) representing the 
                  normalized overlap volume for each bounding box, calculated as the ratio of 
                  total overlap volume to the box's own volume.
        Notes:
            - Self-overlaps (i.e., overlaps where i == j) are excluded from the calculations.
            - The overlap volume is computed by clamping the intersection dimensions along 
              each axis (x, y, z) to ensure non-negative values.
        """
        min_coords = centroids - dimensions / 2
        max_coords = centroids + dimensions / 2
        BS, horizon, _ = min_coords.size()
        # Create pairwise min and max for vectorized computation
        min_i = min_coords.unsqueeze(2)
        max_i = max_coords.unsqueeze(2)
        min_j = min_coords.unsqueeze(1)
        max_j = max_coords.unsqueeze(1)

        overlap_x = torch.clamp(
            torch.min(max_i[..., 0], max_j[..., 0])
            - torch.max(min_i[..., 0], min_j[..., 0]),
            min=0,
        )
        overlap_y = torch.clamp(
            torch.min(max_i[..., 1], max_j[..., 1])
            - torch.max(min_i[..., 1], min_j[..., 1]),
            min=0,
        )
        overlap_z = torch.clamp(
            torch.min(max_i[..., 2], max_j[..., 2])
            - torch.max(min_i[..., 2], min_j[..., 2]),
            min=0,
        )

        overlap_volume = overlap_x * overlap_y * overlap_z

        # Mask out self-overlaps  i == j
        mask = torch.eye(horizon, device=min_coords.device).unsqueeze(0)
        overlap_volume = overlap_volume * (1 - mask)
        total_cost = overlap_volume.sum(dim=(2))
        total_volume = dimensions[:, :, 0] * dimensions[:, :, 1] * dimensions[:, :, 2]
        return total_cost, total_cost / total_volume
    
    def calculate_packing_density(self,centroids,dimensions,placed_mask):
        """
        Expects a valid packing and normalized dimensions.
        Args:
            centroids: Tensor of shape (BS, seq_len, 3)
            dimensions: Tensor of shape (BS, seq_len, 3)
        Returns 
            packing_density: Tensor of shape (BS) 
        """

        placed_mask = placed_mask.bool()

        # Expand mask to match dimensions
        mask_expanded = placed_mask.unsqueeze(2)  # (BS, num_items, 1)

        # Mask centroids and dimensions
        masked_centroids = centroids * mask_expanded
        masked_dimensions = dimensions * mask_expanded

        # Set invalid dimensions to zero so they don't contribute to the sum
        packing_density=torch.sum(torch.prod(masked_dimensions,dim=2),dim=1)
        return packing_density
    
    def calculate_packing_density_envelope(self, centroids, dimensions, placed_mask):
        """
        Calculate the packing density of placed items within their minimal bounding envelope.

        Args:
            centroids (torch.Tensor): Shape (batch_size, num_items, num_dimensions) — item positions.
            dimensions (torch.Tensor): Shape (batch_size, num_items, num_dimensions) — item sizes.
            placed_mask (torch.Tensor): Shape (batch_size, num_items) — boolean mask for placed items.

        Returns:
            torch.Tensor: Shape (batch_size,) — packing density per instance.
        """
        # Ensure mask is boolean
        placed_mask = placed_mask.bool()

        # Expand mask to match dimensions
        mask_expanded = placed_mask.unsqueeze(2)  # (BS, num_items, 1)

        # Mask centroids and dimensions
        masked_centroids = centroids * mask_expanded
        masked_dimensions = dimensions * mask_expanded

        # Compute packed volume
        volume_packing = torch.sum(torch.prod(masked_dimensions, dim=2), dim=1)  # (BS,)

        # Compute min and max coordinates of bounding box (ignoring unplaced)
        min_coords = torch.min(masked_centroids - masked_dimensions / 2 + (~mask_expanded) * 1e9, dim=1).values
        max_coords = torch.max(masked_centroids + masked_dimensions / 2 - (~mask_expanded) * 1e9, dim=1).values

        # Clamp to ensure no negative volume due to invalid inputs
        envelope_dims = torch.clamp(max_coords - min_coords, min=1e-6)

        # Compute envelope volume
        volume_envelope = torch.prod(envelope_dims, dim=1)

        return volume_packing / volume_envelope
    
    def calculate_UR(self, centroids, dimensions, placed_mask, container_dims=(1, 1, 1)):
        """
        Calculate packing density with fixed container in x,y and minimal envelope in z.

        Args:
            centroids (torch.Tensor): (BS, N, 3) — item centroids
            dimensions (torch.Tensor): (BS, N, 3) — item dimensions
            placed_mask (torch.Tensor): (BS, N) — mask of placed items
            container_dims (Tuple): (L, B, H) — container dimensions

        Returns:
            torch.Tensor: (BS,) — packing density
        """
        BS, N, _ = centroids.shape
        placed_mask = placed_mask.bool()
        mask_expanded = placed_mask.unsqueeze(2)  # (BS, N, 1)

        # Volumes of placed cuboids
        masked_dimensions = dimensions * mask_expanded
        volume_packing = torch.sum(torch.prod(masked_dimensions, dim=2), dim=1)  # (BS,)

        # Envelope in z direction only
        min_z = torch.min(
            centroids[:, :, 2] - dimensions[:, :, 2] / 2 + (~placed_mask) * 1e9, dim=1
        ).values
        max_z = torch.max(
            centroids[:, :, 2] + dimensions[:, :, 2] / 2 - (~placed_mask) * 1e9, dim=1
        ).values
        envelope_z = torch.clamp(max_z - min_z, min=1e-6)  # avoid div by zero

        # Envelope volume = full container in x,y × envelope_z
        L, B, _ = container_dims
        volume_envelope = L * B * envelope_z

        return volume_packing/volume_envelope

    def calculate_support_area_metric(self, centroids, dimensions, placed_mask, tolerance=1e-3):
        """
        Computes the supported area of each placed cuboid's bottom face by other placed cuboids' top faces.

        Args:
            centroids: Tensor of shape (BS, seq_len, 3)
            dimensions: Tensor of shape (BS, seq_len, 3)
            placed_mask: Tensor of shape (BS, seq_len), boolean mask for placed items
            tolerance: Float. Tolerance to consider z-alignment for support.

        Returns:
            supported_areas: Tensor of shape (BS, seq_len)
            percentage_support: Tensor of shape (BS, seq_len)
        """
        BS, seq_len, _ = centroids.shape

        # Compute geometric bounds
        bottom_z = centroids[:, :, 2] - dimensions[:, :, 2] / 2
        top_z = centroids[:, :, 2] + dimensions[:, :, 2] / 2
        x_min = centroids[:, :, 0] - dimensions[:, :, 0] / 2
        x_max = centroids[:, :, 0] + dimensions[:, :, 0] / 2
        y_min = centroids[:, :, 1] - dimensions[:, :, 1] / 2
        y_max = centroids[:, :, 1] + dimensions[:, :, 1] / 2

        supported_areas = torch.zeros(BS, seq_len, device=centroids.device)

        for i in range(seq_len):
            # Only compute for placed target items
            is_placed_i = placed_mask[:, i]  # (BS,)
            if not is_placed_i.any():
                continue

            # Target cuboid i's parameters
            bzi = bottom_z[:, i].unsqueeze(1)
            xi_min, xi_max = x_min[:, i].unsqueeze(1), x_max[:, i].unsqueeze(1)
            yi_min, yi_max = y_min[:, i].unsqueeze(1), y_max[:, i].unsqueeze(1)

            # Z alignment check (only with placed j's)
            z_align = torch.isclose(bzi, top_z, atol=tolerance) & placed_mask  # (BS, seq_len)

            # X and Y overlap
            x_overlap = torch.clamp(torch.min(xi_max, x_max) - torch.max(xi_min, x_min), min=0)
            y_overlap = torch.clamp(torch.min(yi_max, y_max) - torch.max(yi_min, y_min), min=0)

            # Final support area from j cuboids to i
            area = x_overlap * y_overlap * z_align.float()

            # Handle ground support (z ≈ 0)
            ground_contact = torch.isclose(bzi.squeeze(1), torch.tensor(0.0, device=centroids.device), atol=tolerance)
            area[:, i] = torch.where(
                ground_contact,
                (xi_max - xi_min).squeeze(1) * (yi_max - yi_min).squeeze(1),
                area[:, i]
            )

            # Only write support for placed i's
            supported_areas[:, i] = torch.where(
                is_placed_i,
                area.sum(dim=1),
                torch.tensor(-1.0, device=centroids.device)
            )

        # Base area for each cuboid
        base_area = dimensions[:, :, 0] * dimensions[:, :, 1]
        percentage_support = supported_areas / base_area

        # For unplaced items, override both with -1
        unplaced_mask = ~placed_mask
        supported_areas[unplaced_mask] = -1
        percentage_support[unplaced_mask] = -1

        return supported_areas, percentage_support
