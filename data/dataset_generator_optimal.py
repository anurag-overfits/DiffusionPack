import random

import numpy as np
from sklearn.model_selection import train_test_split
from visualize_dataset import plot_cuboids
import pickle


def divide_cuboid(original_dimensions, divisions, min_dim, quantized=False):
    """
    Divide a cuboid into smaller cuboids while maintaining the original volume and shape.

    Parameters:
    - original_dimensions: tuple (length, width, height) of the original cuboid
    - divisions: Number of divisions (number of smaller cuboids to create)
    - min_dim: Minimum possible dimension of a cuboid on any side

    Returns:
    - A list of tuples: Each tuple contains centroid position and dimensions (x, y, z, l, w, h)
    """
    length, width, height = original_dimensions
    cuboids = [(0, 0, 0, length, width, height)]  # Start with the full cuboid

    curr_divisions = 1
    attempts = 0
    max_attempts = 1000
    while curr_divisions < divisions and attempts < max_attempts:  # Perform divisions
        attempts += 1
        idx = random.randint(0, len(cuboids) - 1)  # Select a random cuboid
        x, y, z, l, w, h = cuboids.pop(idx)

        # Randomly choose a dimension to split based on probabilities
        total_length = l + w + h
        probabilities = [l / total_length, w / total_length, h / total_length]
        split_dimension = random.choices(["length", "width", "height"], probabilities)[
            0
        ]

        def get_valid_split_points(size, min_dim):
            # Ensure size can be split
            if size < 2 * min_dim:
                return []
            # Generate valid splits that are multiples of min_dim and keep both sides >= min_dim
            return [s for s in np.arange(min_dim, size, min_dim) if s <= size - min_dim]

        if split_dimension == "length" and l > 2 * min_dim:
            if quantized:
                valid_splits = get_valid_split_points(l, min_dim)
                if valid_splits:
                    split_point = random.choice(valid_splits)
                else:
                    cuboids.append((x, y, z, l, w, h))  # Cannot split, skip
                    continue  # skip this iteration
            else:
                split_point = random.uniform(min_dim, l - min_dim)
            cuboids.append((x, y, z, split_point, w, h))
            cuboids.append((x + split_point, y, z, l - split_point, w, h))
            curr_divisions += 1

        elif split_dimension == "width" and w > 2 * min_dim:
            if quantized:
                valid_splits = get_valid_split_points(w, min_dim)
                if valid_splits:
                    split_point = random.choice(valid_splits)
                else:
                    cuboids.append((x, y, z, l, w, h))  # Cannot split, skip
                    continue  # skip this iteration
            else:
                split_point = random.uniform(min_dim, w - min_dim)
            cuboids.append((x, y, z, l, split_point, h))
            cuboids.append((x, y + split_point, z, l, w - split_point, h))
            curr_divisions += 1

        elif split_dimension == "height" and h > 2 * min_dim:
            if quantized:
                valid_splits = get_valid_split_points(h, min_dim)
                if valid_splits:
                    split_point = random.choice(valid_splits)
                else:
                    cuboids.append((x, y, z, l, w, h))  # Cannot split, skip
                    continue  # skip this iteration
            else:
                split_point = random.uniform(min_dim, h - min_dim)
            cuboids.append((x, y, z, l, w, split_point))
            cuboids.append((x, y, z + split_point, l, w, h - split_point))
            curr_divisions += 1
        else:
            # If unable to split, add the cuboid back
            cuboids.append((x, y, z, l, w, h))

        # Calculate centroids for each cuboid
    cuboid_data = []
    for x, y, z, l, w, h in cuboids:
        centroid_x = x + l / 2
        centroid_y = y + w / 2
        centroid_z = z + h / 2
        cuboid_data.append([[centroid_x, centroid_y, centroid_z], [l, w, h]])
    return np.array(cuboid_data)

def normalize_cuboids(cuboid_data, container_dimensions):
    """
    Normalize cuboid centroid positions and dimensions to be in [0, 1],
    relative to the container dimensions.

    Parameters:
    - cuboid_data: numpy array of shape (N, 2, 3)
                   Each entry is [[cx, cy, cz], [l, w, h]]
    - container_dimensions: tuple of original (length, width, height)

    Returns:
    - Normalized cuboid_data (positions and sizes) as a numpy array
    """
    container_dims = np.array(container_dimensions)

    positions = cuboid_data[:, 0]  # (N, 3)
    sizes = cuboid_data[:, 1]  # (N, 3)

    norm_positions = positions / container_dims
    norm_sizes = sizes / container_dims

    return np.stack([norm_positions, norm_sizes], axis=1)


import random
import pickle
from sklearn.model_selection import train_test_split

# -------------------------------------------------------------------
# Helper functions assumed to exist in your codebase
# divide_cuboid, normalize_cuboids must already be imported
# -------------------------------------------------------------------


def main(seed) -> None:
    # ---------------------------------------------------------------
    # CENTRAL CONFIGURATION
    # ---------------------------------------------------------------
    # seed = 42  # 42 for train and eval, 84 for test (parameter tuning has been done test, eval is unseen here)
    random.seed(seed)

    config: dict = {
        "original_cuboid_dim": 10,  # edge length of the reference cuboid
        "num_divisions": 16,  # default subdivision count
        "min_dim": 1,  # minimum size of any face
        "num_data_points": 1000,  # total synthetic samples
        "test_split": 0.20,  # fraction reserved for testing
        "variable_divisions": True,  # toggle variable subdivisions ie 1-16
        "min_variable_divisions": 8,  # lower bound for variability
        "normalize": True,  # apply [0,1] scaling
        "quantized": True,  # discreteness flag
        "variable_container": True,  # random container size
        "only_vary_h": True,  # container gets varied only in h direction
        "min_dim_container": 1,  # lower bound for container side
        # extra misc settings
        "seed": seed,  # RNG seed for reproducibility
    }
    config["output_pickle_name"] = (
        f"{config['num_divisions']}_h_hat_{config['only_vary_h']}_quantized_min_dim_{config['min_dim']}_seed{config['seed']}"
    )

    rng = random.Random(config["seed"])
    all_trajectories: list = []

    # SYNTHETIC DATA GENERATION
    for _ in range(config["num_data_points"]):
        # 1. Sample container size
        if config["variable_container"]:
            if config["only_vary_h"]:
                container_dim = tuple((
                    config["original_cuboid_dim"],
                    config["original_cuboid_dim"],
                    rng.randint(
                        config["min_dim_container"], config["original_cuboid_dim"]
                    ),)
                )
            else:
                container_dim = tuple(
                    rng.randint(
                        config["min_dim_container"], config["original_cuboid_dim"]
                    )
                    for _ in range(3)
                )
        else:
            container_dim = (config["original_cuboid_dim"],) * 3

        # 2. Decide how many subdivisions to create
        if config["variable_divisions"]:
            divisions = rng.randint(
                config["min_variable_divisions"], config["num_divisions"]
            )
        else:
            divisions = config["num_divisions"]

        # 3. Subdivide
        result = divide_cuboid(
            container_dim, divisions, config["min_dim"], quantized=config["quantized"]
        )

        # 4. Optional normalisation
        if config["normalize"]:
            ref_dim = (config["original_cuboid_dim"],) * 3
            result = normalize_cuboids(result, ref_dim)

        all_trajectories.append(result)

    # QUICK PREVIEW (remove if not needed)
    last_result = all_trajectories[-1]
    for idx, (centroid, dimensions) in enumerate(last_result):
        print(f"Cuboid {idx + 1}: Centroid {centroid}, Dimensions {dimensions}")

    # ---------------------------------------------------------------
    # SPLIT & SERIALISE
    # ---------------------------------------------------------------
    train, test = train_test_split(
        all_trajectories, test_size=config["test_split"], random_state=config["seed"]
    )
    # import ipdb

    # ipdb.set_trace()

    # with open("BM"+config["output_pickle_name"]+".pickle", "wb") as fh:
    #     pickle.dump({'config':config,'data':all_trajectories}, fh)

    # print(f"Saved dataset to '{config['output_pickle_name']}'")

    with open("train_" + config["output_pickle_name"] + "_5M.pickle", "wb") as outfile:
        pickle.dump({"config": config, "data": train}, outfile)

    with open("test_" + config["output_pickle_name"] + "_5M.pickle", "wb") as outfile:
        pickle.dump({"config": config, "data": test}, outfile)


if __name__ == "__main__":
    for i in [42]:
        print(f"\n[INFO] Running with seed {i}")
        main(i)
