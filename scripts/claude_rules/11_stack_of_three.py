# command: "Stack the blue box on the orange box and the yellow box on the blue box, with orange on the ground."
def project_centroids(centroids, dimensions, index_dict):
    orange = index_dict["orange"]
    blue = index_dict["blue"]
    yellow = index_dict["yellow"]
    centroids = centroids.clone()
    centroids[:, orange, 2] = dimensions[:, orange, 2] / 2
    for lower, upper in [(orange, blue), (blue, yellow)]:
        top = centroids[:, lower, 2] + dimensions[:, lower, 2] / 2
        centroids[:, upper, 2] = top + dimensions[:, upper, 2] / 2
        half = dimensions[:, upper, :2] / 2
        centroids[:, upper, :2] = torch.minimum(torch.maximum(centroids[:, lower, :2], half), 1 - half)
    return centroids
