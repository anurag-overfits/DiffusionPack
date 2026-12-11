import matplotlib.pyplot as plt
import numpy as np
import random
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
def plot_cuboids(cuboids):

    fig = plt.figure(figsize=(10,6))
    ax = fig.add_subplot(111, projection='3d')

    def get_cuboid_vertices(centroid, dimensions):
        """Returns the vertices of a cuboid given its centroid and dimensions."""
        x, y, z = centroid
        dx, dy, dz = dimensions

        # Calculate the corner points
        x_min, x_max = x - dx / 2, x + dx / 2
        y_min, y_max = y - dy / 2, y + dy / 2
        z_min, z_max = z - dz / 2, z + dz / 2

        vertices = [
            [x_min, y_min, z_min], [x_max, y_min, z_min], [x_max, y_max, z_min], [x_min, y_max, z_min],  # Bottom face
            [x_min, y_min, z_max], [x_max, y_min, z_max], [x_max, y_max, z_max], [x_min, y_max, z_max],  # Top face
        ]

        return np.array(vertices)

    def get_cuboid_faces(vertices):
        """Returns the six faces of the cuboid as a list of vertex indices."""
        faces = [
            [0, 1, 2, 3],  # Bottom
            [4, 5, 6, 7],  # Top
            [0, 1, 5, 4],  # Front
            [2, 3, 7, 6],  # Back
            [0, 3, 7, 4],  # Left
            [1, 2, 6, 5],  # Right
        ]
        return faces
    
    for cuboid in cuboids:
        centroid = cuboid[0]
        dimensions = cuboid[1]
        # import ipdb; ipdb.set_trace() 
        if not np.all(dimensions):
            continue    
        # color=cuboid[2]

        # Generate random color for the cuboid
        color = [random.random() for _ in range(3)]
        vertices = get_cuboid_vertices(centroid, dimensions)
        faces = get_cuboid_faces(vertices)

        for face in faces:
            face_vertices = vertices[face]
            poly3d = [[tuple(vertex) for vertex in face_vertices]]
            ax.add_collection3d(Poly3DCollection(poly3d, facecolors=color, linewidths=1, edgecolors='k', alpha=0.8))

    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")
    # ax.set_xticks(range(0, 1))
    # ax.set_yticks(range(0, 1))
    # ax.set_zticks(range(0, 1))
    plt.show()
    # plt.savefig(f'cuboids_{len(cuboids)}')
    plt.close()


if __name__=="__main__":
# Reads from a file
    import argparse, os, pickle
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="dataset .pickle to inspect")
    file_path = os.path.abspath(ap.parse_args().file)
    with open(file_path,"rb") as infile: 
        data=pickle.load(infile)

    import ipdb; ipdb.set_trace()
    # plot_cuboids(data[1])
