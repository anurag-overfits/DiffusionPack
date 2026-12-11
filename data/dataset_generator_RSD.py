import numpy as np
import random
import pickle
from visualize_dataset import plot_cuboids


def sample_cuboids(num_cuboids=24, container_dim=(10, 10, 10), seed=None):
    """
    Generate a set of cuboids by uniform sampling of dimensions and centroids.

    Args:
        num_cuboids (int): Number of cuboids per dataset sample.
        container_dim (tuple): (L, W, H) size of the container.
        seed (int, optional): RNG seed.

    Returns:
        np.ndarray: Array of shape (num_cuboids, 2, 3), where each entry is:
                    [[cx, cy, cz], [l, w, h]] (normalized to [0,1]).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    L, W, H = container_dim
    cuboids = []

    for _ in range(num_cuboids):
        # 1. Sample dimensions (uniform integers in [2,5])
        l = random.randint(2, 5)
        w = random.randint(2, 5)
        h = random.randint(2, 5)

        # 2. Sample centroid within container so cuboid fits
        cx = random.uniform(l / 2, L - l / 2)
        cy = random.uniform(w / 2, W - w / 2)
        cz = random.uniform(h / 2, H - h / 2)

        cuboids.append([[cx, cy, cz], [l, w, h]])

    cuboids = np.array(cuboids)

    # 3. Normalize positions and dimensions to [0,1]
    container_arr = np.array(container_dim)
    cuboids[:, 0] = cuboids[:, 0] / container_arr
    cuboids[:, 1] = cuboids[:, 1] / container_arr

    return cuboids


def main(seed=42):
    config = {
        "container_dim": (10, 10, 10),
        "num_cuboids": 32,
        "num_data_points": 1000,
        "seed": seed,
    }

    rng = random.Random(seed)
    all_samples = []

    for _ in range(config["num_data_points"]):
        sample = sample_cuboids(
            num_cuboids=config["num_cuboids"],
            container_dim=config["container_dim"],
            seed=rng.randint(0,1000),  # independent randomness per sample
        )
        # import ipdb; ipdb.set_trace()
        # plot_cuboids(sample)
        all_samples.append(sample)

    # Quick check
    last = all_samples[-1]
    for idx, (centroid, dims) in enumerate(last):
        print(f"Cuboid {idx+1}: Centroid {centroid}, Dimensions {dims}")

    # Save
    filename = f"RSD_{config['num_cuboids']}_min_dim_1_quantized_seed{config['seed']}.pickle"
    with open(filename, "wb") as fh:
        pickle.dump({"config": config, "data": all_samples}, fh)
    print(f"Saved dataset to {filename}")

if __name__ == "__main__":
    for s in [0, 1, 42, 84, 99]:
        print(f"\n[INFO] Running with seed {s}")
        main(s)
