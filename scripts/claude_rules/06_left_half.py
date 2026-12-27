# command: "Keep the cyan and teal boxes entirely in the left half of the bin."
def project_centroids(centroids, dimensions, index_dict):
    centroids = centroids.clone()
    for name in ["cyan", "teal"]:
        i = index_dict[name]
        half = dimensions[:, i, 0] / 2
        centroids[:, i, 0] = torch.clamp(centroids[:, i, 0], min=half, max=0.5 - half)
    return centroids
