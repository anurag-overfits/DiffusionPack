# command: "The top of the olive box must not exceed height 0.4."
def project_centroids(centroids, dimensions, index_dict):
    o = index_dict["olive"]
    centroids = centroids.clone()
    max_z = 0.4 - dimensions[:, o, 2] / 2
    centroids[:, o, 2] = torch.minimum(centroids[:, o, 2], max_z)
    centroids[:, o, 2] = torch.maximum(centroids[:, o, 2], dimensions[:, o, 2] / 2)
    return centroids
