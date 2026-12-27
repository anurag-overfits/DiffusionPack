# command: "The yellow box must sit immediately to the right of the olive box, both on the ground."
def project_centroids(centroids, dimensions, index_dict):
    a = index_dict["yellow"]
    b = index_dict["olive"]
    centroids = centroids.clone()
    centroids[:, b, 2] = dimensions[:, b, 2] / 2
    centroids[:, a, 2] = dimensions[:, a, 2] / 2
    x = centroids[:, b, 0] + dimensions[:, b, 0] / 2 + dimensions[:, a, 0] / 2
    centroids[:, a, 0] = torch.clamp(x, min=dimensions[:, a, 0] / 2, max=1 - dimensions[:, a, 0] / 2)
    half_y = dimensions[:, a, 1] / 2
    centroids[:, a, 1] = torch.clamp(centroids[:, b, 1], min=half_y, max=1 - half_y)
    return centroids
