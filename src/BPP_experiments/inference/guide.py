import torch
import numpy as np
import torch.nn.functional as F
from typing import Callable


class CustomCostGuideManager:
    def __init__(self):
        pass

    def compute_gradient(self,cost_function, positions, dimensions):
        """
        Computes the gradient of a given cost function with respect to positions.
        Returns a tensor shape: [BS,Horizon,channels=3]
        """
        positions.requires_grad_(True)
        costs = cost_function(positions, dimensions)
        if costs.dim() != 2 or costs.shape[0] != positions.shape[0] or costs.shape[1]!=positions.shape[1]:
            raise ValueError("The cost function must return a cost of following shape (BS,Horizon)")

        gradients = torch.autograd.grad(
            outputs=costs,
            inputs=positions,
            grad_outputs=torch.ones_like(costs),
            retain_graph=False,
            create_graph=True, 
            allow_unused=True,
        )[0]
        return gradients 
    
    def compute_cost_heavy_items_at_bottom(self, centroids, dimensions):
        """
        Penalize large items being placed high in the vertical (z) axis.

        Args:
            centroids (torch.Tensor): shape (BS, seq_len, 3), the (x, y, z) centroids.
            dimensions (torch.Tensor): shape (BS, seq_len, 3), the (w, h, d) sizes.

        Returns:
            torch.Tensor: shape (BS, seq_len), the cost for each item.
        """
        # Extract z-coordinate of centroids (height position)
        z_centroids = centroids[:, :, 2]  # (BS, seq_len)

        # Estimate "heaviness" as volume = w * h * d
        volume = dimensions.prod(dim=2)  # (BS, seq_len)

        # Cost: higher volume should be lower (i.e., low z). So multiply z by volume.
        cost = z_centroids * volume  # (BS, seq_len)

        return cost

    def compute_cost_group_similar_items(self, centroids, dimensions):
        """
        Encourage items with similar dimensions to be spatially close.

        Args:
            centroids (torch.Tensor): shape (BS, seq_len, 3)
            dimensions (torch.Tensor): shape (BS, seq_len, 3)

        Returns:
            torch.Tensor: shape (BS, seq_len), the grouping cost for each item.
        """
        BS, seq_len, _ = centroids.shape

        # Normalize dimensions for scale invariance
        dim_norm = F.normalize(dimensions, dim=2)  # (BS, seq_len, 3)

        # Compute pairwise similarity in dimensions (cosine similarity)
        dim_sim = torch.bmm(dim_norm, dim_norm.transpose(1, 2))  # (BS, seq_len, seq_len)

        # Compute pairwise distances between centroids
        centroids_exp1 = centroids.unsqueeze(2)  # (BS, seq_len, 1, 3)
        centroids_exp2 = centroids.unsqueeze(1)  # (BS, 1, seq_len, 3)
        dist_sq = torch.sum((centroids_exp1 - centroids_exp2) ** 2, dim=-1)  # (BS, seq_len, seq_len)

        # Cost: similarity * distance — we want similar items to be close => high similarity + high distance is bad
        cost_matrix = 10*dim_sim * dist_sq  # (BS, seq_len, seq_len)

        # Sum over neighbors for each item
        cost = cost_matrix.sum(dim=2)  # (BS, seq_len)

        return cost
    
    def compute_total_cost(self,centroids,dimensions):
        # total_cost=-self.compute_cost_heavy_items_at_bottom(centroids,dimensions)
        total_cost=-self.compute_cost_group_similar_items(centroids,dimensions)
        return total_cost


class CostGuideManager:
    def __init__(self):
        pass

    def compute_gradient(self,cost_function, positions, dimensions):
        """
        Computes the gradient of a given cost function with respect to positions.
        Returns a tensor shape: [BS,Horizon,channels=3]
        """
        positions.requires_grad_(True)
        costs = cost_function(positions, dimensions)
        if costs.dim() != 2 or costs.shape[0] != positions.shape[0] or costs.shape[1]!=positions.shape[1]:
            raise ValueError("The cost function must return a cost of following shape (BS,Horizon)")

        gradients = torch.autograd.grad(
            outputs=costs,
            inputs=positions,
            grad_outputs=torch.ones_like(costs),
            retain_graph=False,
            create_graph=True,
            allow_unused=True,
        )[0]
        return gradients

    #############################################################################
    # costs

    def compute_overlap_cost(self,min_coords, max_coords):
        BS,horizon,_=min_coords.size()
        # Create pairwise min and max for vectorized computation
        min_i = min_coords.unsqueeze(2)
        max_i = max_coords.unsqueeze(2)
        min_j = min_coords.unsqueeze(1) 
        max_j = max_coords.unsqueeze(1)

        overlap_x = torch.clamp(torch.min(max_i[..., 0], max_j[..., 0]) - torch.max(min_i[..., 0], min_j[..., 0]), min=0)
        overlap_y = torch.clamp(torch.min(max_i[..., 1], max_j[..., 1]) - torch.max(min_i[..., 1], min_j[..., 1]), min=0)
        overlap_z = torch.clamp(torch.min(max_i[..., 2], max_j[..., 2]) - torch.max(min_i[..., 2], min_j[..., 2]), min=0)

        overlap_volume = overlap_x * overlap_y * overlap_z

        # Mask out self-overlaps  i == j
        mask = torch.eye(horizon, device=min_coords.device).unsqueeze(0)  
        overlap_volume = overlap_volume * (1 - mask)
        total_cost = overlap_volume.sum(dim=(2)) 
        return total_cost

    def compute_outside_volume(self,cuboid_min, cuboid_max):
        """
        Computes the volume of the cuboid that lies outside the container [-1,1]^3 for a batch.

        Parameters:
            cuboid_min: (B, K, 3) Tensor - Minimum coordinates of K cuboids in B batches.
            cuboid_max: (B, K, 3) Tensor - Maximum coordinates of K cuboids in B batches.

        Returns:
            outside_volume: (B, K) Tensor containing the volume of each cuboid that extends outside the container.
        """
        cuboid_volume = torch.prod(cuboid_max - cuboid_min, dim=2)

        # Container bounds
        container_min = torch.tensor([0, 0, 0], device=cuboid_min.device, dtype=cuboid_min.dtype)
        container_max = torch.tensor([1, 1, 1], device=cuboid_max.device, dtype=cuboid_max.dtype)

        # Compute intersection box
        intersect_min = torch.maximum(cuboid_min, container_min)
        intersect_max = torch.minimum(cuboid_max, container_max)

        # Compute intersection volume
        intersection_size = torch.clamp(intersect_max - intersect_min, min=0)  # Ensure non-negative
        intersect_volume = torch.prod(intersection_size, dim=2)

        # Compute outside volume
        outside_volume = cuboid_volume - intersect_volume
        return outside_volume

    def calculate_distance(self,cuboid_min, cuboid_max):
        """
        Computes a cost based on how far the cuboid is from the origin, penalizing cuboids outside the container.

        Parameters:
            cuboid_min: (B, K, 3) Tensor - Minimum coordinates of K cuboids in B batches.
            cuboid_max: (B, K, 3) Tensor - Maximum coordinates of K cuboids in B batches.

        Returns:
            costs: (B, K) Tensor containing the distance-based penalty for each cuboid.
        """
        centroids = (cuboid_min + cuboid_max) / 2
        distances = torch.sum(torch.abs(centroids), dim=2)
        # distances = torch.sum(centroids ** 2, dim=2)  # Squared Euclidean distance from origin

        container_min = torch.full_like(centroids, -1)
        container_max = torch.full_like(centroids, 1)

        masks = torch.all((cuboid_min >= container_min) & (cuboid_max <= container_max), dim=2)
        costs = torch.where(~masks, distances, torch.zeros_like(distances))  # Apply cost if outside

        return costs

    def compute_total_cost(self,centroids, dimensions):
        """
        Computes the total cost for a batch of cuboids by summing distance-based cost and outside volume cost.

        Parameters:
            centroids: (B, K, 3) Tensor - Centroid coordinates of K cuboids in B batches.
            dimensions: (B, K, 3) Tensor - Dimensions (width, height, depth) of K cuboids in B batches.

        Returns:
            total_cost: (B, K) Tensor containing the total cost for each cuboid.
        """
        cuboid_min = centroids - dimensions / 2
        cuboid_max = centroids + dimensions / 2
        total_cost=self.compute_overlap_cost(cuboid_min,cuboid_max)+self.compute_outside_volume(cuboid_min,cuboid_max)
        return total_cost
    
class InPaintManager:
    def __init__(self):
        pass

    def inpaint_position_func(
        self,
        cuboid_positions: torch.Tensor,
        inpaint_function: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """
        Apply a user-defined inpainting function to cuboid positions.

        Args:
            cuboid_positions: Tensor of shape (..., 3) representing positions.
            inpaint_function: Callable that takes a tensor and returns a modified tensor.

        Returns:
            Modified cuboid positions as a torch.Tensor.
        """
        modified_positions = inpaint_function(cuboid_positions)
        return modified_positions


    def inpaint_position_dict(self, cuboid_positions: torch.Tensor, inpaint_positions: dict) -> torch.Tensor:
            """
            Inpaints specified positions in a cuboid position tensor.
            Parameters:
            cuboid_positions : torch.Tensor of shape (N, seq_len, 3)

            inpaint_positions : dict specifying which positions to inpaint.
                { cuboid_index (int): {'x': value, 'y': value, 'z': value}, ... }

            Returns:
            torch.Tensor: The updated cuboid positions tensor with specified values replaced.
            """
            for cuboid_index, coord_dict in inpaint_positions.items():
                for coord, value in coord_dict.items():
                    coord = coord.lower()
                    if coord == 'x':
                        cuboid_positions[:, cuboid_index, 0] = value
                    elif coord == 'y':
                        cuboid_positions[:, cuboid_index, 1] = value
                    elif coord == 'z':
                        cuboid_positions[:, cuboid_index, 2] = value
                    else:
                        raise ValueError(f"Invalid coordinate '{coord}' for inpainting. Use 'x', 'y', or 'z'.")

            return cuboid_positions


if __name__ == "__main__":
    # Example usage

    # Create a random tensor representing (N=1, seq_len=4, 3D positions)
    positions = torch.randint(0, 10, (1, 4, 3))

    # Dictionary specifying which values to overwrite
    inpaint_positions = {
        0: {'x': 5},
        1: {'y': 4},
        2: {'x': 1, 'y': 2, 'z': 3},
    }

    # Instantiate and apply inpainting
    inpaint_manager = InPaintManager()
    updated_positions = inpaint_manager.inpaint_position(positions.clone(), inpaint_positions)