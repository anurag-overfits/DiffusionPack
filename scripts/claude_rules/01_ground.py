# command: "Place the blue box on the ground."
def project_centroids(centroids, dimensions, index_dict):
    b = index_dict["blue"]
    centroids = centroids.clone()
    centroids[:, b, 2] = dimensions[:, b, 2] / 2
    return centroids
