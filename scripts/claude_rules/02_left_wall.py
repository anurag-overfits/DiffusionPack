# command: "Push the green box against the left wall."
def project_centroids(centroids, dimensions, index_dict):
    g = index_dict["green"]
    centroids = centroids.clone()
    centroids[:, g, 0] = dimensions[:, g, 0] / 2
    return centroids
