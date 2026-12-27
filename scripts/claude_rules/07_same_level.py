# command: "Put the purple box and the gray box at the same height, both on the ground."
def project_centroids(centroids, dimensions, index_dict):
    p = index_dict["purple"]
    g = index_dict["gray"]
    centroids = centroids.clone()
    centroids[:, p, 2] = dimensions[:, p, 2] / 2
    centroids[:, g, 2] = dimensions[:, g, 2] / 2
    return centroids
