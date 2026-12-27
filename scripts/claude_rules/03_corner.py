# command: "Put the red box in the front-left floor corner."
def project_centroids(centroids, dimensions, index_dict):
    r = index_dict["red"]
    centroids = centroids.clone()
    centroids[:, r, 0] = dimensions[:, r, 0] / 2
    centroids[:, r, 1] = dimensions[:, r, 1] / 2
    centroids[:, r, 2] = dimensions[:, r, 2] / 2
    return centroids
