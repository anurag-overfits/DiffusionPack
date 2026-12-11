# dataloaders and all data processing stuff
import torch
from torch.utils.data import Dataset
import pickle
import numpy as np
import random


def create_subsequence(full_sequence):
    # Creates a subset with min z heuristic, todo: implement DBL fill
    sort_values = full_sequence[:, 0, 2]  # Shape: (n,)
    # Get the sorting indices
    sorted_indices = np.argsort(sort_values)
    # Sort the array based on the indices
    sorted_array = full_sequence[sorted_indices]
    random_index = random.randint(1, len(sorted_array))
    return sorted_array[:random_index, :, :]


class CuboidDataset(Dataset):
    def __init__(
        self,
        pickle_file,
        shuffle_dataset=True,
        transform=None,
        random_length=True,
        weighted_probs=True,
    ):

        with open(pickle_file, "rb") as f:
            data = pickle.load(f)

        # Extract dataset and config in one step
        if isinstance(data, dict):
            dataset, self.config = data.get("data"), data.get("config")
        else:
            dataset, self.config = data, None

        # Sort or keep as is
        if not shuffle_dataset:
            print("Sorting the dataset by sequence length")
            dataset = sorted(dataset, key=lambda x: x.shape[0])

        self.data = dataset
        self.transform = transform
        self.random_length = random_length
        self.weighted_probs = weighted_probs

    def __len__(self):
        return len(self.data)

    def get_config(self):
        if self.config is None:
            print("No config available for this dataset")
        return self.config

    # sort on the basis of the lowest face of the cuboid and resolve clashes based on the distance
    def create_subsequence(self, item):
        # Extract centroids and dimensions
        centroids = item[:, 0, :]  # shape: (seq_len, 3)
        dims = item[:, 1, :]  # shape: (seq_len, 3)

        # Compute lowest face z position
        z_bottoms = centroids[:, 2] - dims[:, 2] / 2

        # Compute 2D (x, y) distances from reference corner (0, 0)
        xy_positions = centroids[:, :2]
        reference_corner = np.array([0, 0])
        xy_distances = np.linalg.norm(xy_positions - reference_corner, axis=1)

        # Lex sort: first by z_bottoms, then xy_distances
        structured = np.core.records.fromarrays(
            [z_bottoms, xy_distances], names="z_bottom, xy_dist"
        )
        sorted_indices = np.argsort(structured, order=["z_bottom", "xy_dist"])

        # Apply sorting
        sorted_cuboids = item[sorted_indices]

        # Subsequence selection
        if self.weighted_probs:
            seq_len = len(sorted_cuboids)
            weights = np.arange(1, seq_len + 1)
            weights = weights / weights.sum()
            random_index = np.random.choice(np.arange(1, seq_len + 1), p=weights)
        else:
            random_index = random.randint(1, len(sorted_cuboids))
        return sorted_cuboids[:random_index]

    def __getitem__(self, idx):
        item = self.data[
            idx
        ]  # shape of the item: (number of cuboids,2,3), centroid, dimension
        if self.random_length:
            item = self.create_subsequence(item)
        # Apply transform if provided
        if self.transform:
            item = self.transform(item)
        # Convert to a PyTorch tensor
        # item is separated into centroids and dimensions in the collate function
        return torch.tensor(item, dtype=torch.float)


# collate function for the padding of dataset
def collate_fn(batch, fixed_length=-1):
    """
    Custom collate function to pad cuboids in the batch to a fixed length.
    Args:
        batch: List of tensors where each tensor has shape (num_cuboids, 2, 3).
        fixed_length: The fixed length to pad each tensor to.
    Returns:
        A centroid tensor of shape (batch_size, fixed_length, 3).
        A dimensions tensor of shape (batch_size, fixed_length, 3).
        A mask tensor of shape (batch_size, fixed_length) indicating valid cuboids.
    """
    batch_size = len(batch)
    if fixed_length == -1:
        max_length = max(item.size(0) for item in batch)
    else:
        max_length = fixed_length
    padded_batch = torch.zeros((batch_size, max_length, 2, 3), dtype=torch.float)
    mask = torch.zeros((batch_size, max_length), dtype=torch.bool)

    for i, item in enumerate(batch):
        num_cuboids = min(item.size(0), max_length)
        padded_batch[i, :num_cuboids] = item[:num_cuboids]
        mask[i, :num_cuboids] = True
    centroids = padded_batch[:, :, 0, :].squeeze(2)
    dimensions = padded_batch[:, :, 1, :].squeeze(2)
    return centroids, dimensions, mask
