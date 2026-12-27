# command: "Put the orange box in the back-right floor corner, the pink box on top of it, and the gray box against the left wall."
def project_centroids(centroids, dimensions, index_dict):
    o = index_dict["orange"]
    p = index_dict["pink"]
    g = index_dict["gray"]
    centroids = centroids.clone()
    centroids[:, o, 0] = 1 - dimensions[:, o, 0] / 2
    centroids[:, o, 1] = 1 - dimensions[:, o, 1] / 2
    centroids[:, o, 2] = dimensions[:, o, 2] / 2
    centroids[:, p, 2] = centroids[:, o, 2] + dimensions[:, o, 2] / 2 + dimensions[:, p, 2] / 2
    half_p = dimensions[:, p, :2] / 2
    centroids[:, p, :2] = torch.minimum(torch.maximum(centroids[:, o, :2], half_p), 1 - half_p)
    centroids[:, g, 0] = dimensions[:, g, 0] / 2
    return centroids
