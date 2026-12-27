# command: "Keep the teal box at least 0.1 to the right of the cyan box, both on the ground."
def project_centroids(centroids, dimensions, index_dict):
    a = index_dict["teal"]
    b = index_dict["cyan"]
    centroids = centroids.clone()
    centroids[:, a, 2] = dimensions[:, a, 2] / 2
    centroids[:, b, 2] = dimensions[:, b, 2] / 2
    min_x = centroids[:, b, 0] + dimensions[:, b, 0] / 2 + 0.1 + dimensions[:, a, 0] / 2
    min_x = torch.clamp(min_x, max=1 - dimensions[:, a, 0] / 2)
    centroids[:, a, 0] = torch.maximum(centroids[:, a, 0], min_x)
    return centroids
