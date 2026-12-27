# command: "Place the magenta box directly on top of the orange box, with orange on the ground."
def project_centroids(centroids, dimensions, index_dict):
    a = index_dict["magenta"]
    b = index_dict["orange"]
    centroids = centroids.clone()
    centroids[:, b, 2] = dimensions[:, b, 2] / 2
    top_b = centroids[:, b, 2] + dimensions[:, b, 2] / 2
    centroids[:, a, 2] = top_b + dimensions[:, a, 2] / 2
    half_a = dimensions[:, a, :2] / 2
    centroids[:, a, :2] = torch.minimum(torch.maximum(centroids[:, b, :2], half_a), 1 - half_a)
    return centroids
