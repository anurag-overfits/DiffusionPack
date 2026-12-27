# command: "At least two of the red, green, blue and yellow boxes must be on the ground."
def project_centroids(centroids, dimensions, index_dict):
    names = ["red", "green", "blue", "yellow"]
    idx = torch.tensor([index_dict[n] for n in names], device=centroids.device)
    centroids = centroids.clone()
    bottoms = centroids[:, idx, 2] - dimensions[:, idx, 2] / 2
    lowest = torch.topk(bottoms, k=2, dim=1, largest=False).indices
    chosen = torch.gather(idx.unsqueeze(0).expand(centroids.shape[0], -1), 1, lowest)
    rows = torch.arange(centroids.shape[0], device=centroids.device).unsqueeze(1)
    centroids[rows, chosen, 2] = dimensions[rows, chosen, 2] / 2
    return centroids
