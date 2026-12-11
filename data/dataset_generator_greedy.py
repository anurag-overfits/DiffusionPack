import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.model_selection import train_test_split
import numpy as np
import random
class Cuboid:
    def __init__(self, position, dimensions):
        self.position = np.array(position)  # [x, y, z]
        self.dimensions = np.array(dimensions)  # [dx, dy, dz]

    def get_vertices(self):
        x, y, z = self.position
        dx, dy, dz = self.dimensions
        return [
            [x, y, z],
            [x + dx, y, z],
            [x + dx, y + dy, z],
            [x, y + dy, z],
            [x, y, z + dz],
            [x + dx, y, z + dz],
            [x + dx, y + dy, z + dz],
            [x, y + dy, z + dz],
        ]
    
def generate_cuboids(container_dimensions, max_cuboids=32):
    """Generate up to `max_cuboids` cuboids with random dimensions that fit in the container."""
    cuboids = []
    max_x, max_y, max_z = container_dimensions

    for _ in range(max_cuboids):
        # Generate random dimensions ensuring they fit within the container
        dx = max(0.1, random.uniform(0.1, max_x / 2)) if max_x >= 1 else 0.1
        dy = max(0.1, random.uniform(0.1, max_y / 2)) if max_y >= 1 else 0.1
        dz = max(0.1, random.uniform(0.1, max_z / 2)) if max_z >= 1 else 0.1

        cuboids.append(Cuboid([0, 0, 0], [dx, dy, dz]))

    return cuboids

def is_overlap(cuboid1, cuboid2):
    """Check if two cuboids overlap."""
    pos1, dim1 = cuboid1.position, cuboid1.dimensions
    pos2, dim2 = cuboid2.position, cuboid2.dimensions

    return not (
        pos1[0] + dim1[0] <= pos2[0] or pos2[0] + dim2[0] <= pos1[0] or
        pos1[1] + dim1[1] <= pos2[1] or pos2[1] + dim2[1] <= pos1[1] or
        pos1[2] + dim1[2] <= pos2[2] or pos2[2] + dim2[2] <= pos1[2]
    )

# def pack_cuboids(container_dimensions, cuboids):
#     # Sort cuboids by volume in descending order to prioritize larger cuboids at the bottom
#     cuboids.sort(key=lambda c: np.prod(c.dimensions), reverse=True)

#     packed_cuboids = []
#     container_bounds = np.array(container_dimensions)

#     for cuboid in cuboids:
#         placed = False
#         for x in range(container_bounds[0] - cuboid.dimensions[0] + 1):
#             for y in range(container_bounds[1] - cuboid.dimensions[1] + 1):
#                 for z in range(container_bounds[2] - cuboid.dimensions[2] + 1):
#                     cuboid.position = np.array([x, y, z])
#                     if np.all(0 <= cuboid.position) and np.all(cuboid.position + cuboid.dimensions <= container_bounds) and \
#                             not any(is_overlap(cuboid, p) for p in packed_cuboids):
#                         packed_cuboids.append(Cuboid(cuboid.position/10-0.5, cuboid.dimensions/10-0.5))
#                         placed = True
#                         break
#                 if placed:  
#                     break
#             if placed:
#                 break
#         if not placed:
#             print(f"Cuboid {cuboid.dimensions} could not be placed.")

#     return packed_cuboids

def pack_cuboids(container_dimensions, cuboids):
    """Pack cuboids into a container using min-z heuristic with stability enforcement."""
    # Sort cuboids by volume in descending order to prioritize larger cuboids at the bottom
    cuboids.sort(key=lambda c: np.prod(c.dimensions), reverse=True)

    packed_cuboids = []
    container_bounds = np.array(container_dimensions)

    def is_stable(cuboid):
        """Check if a cuboid is stable (fully supported from below)."""
        # If cuboid is on the container floor, it is stable
        if cuboid.position[2] == 0:
            return True

        # Otherwise, check if it is supported by other packed cuboids
        for other in packed_cuboids:
            # Check if the bottom face of the cuboid overlaps with the top face of the supporting cuboid
            if (
                cuboid.position[2] == other.position[2] + other.dimensions[2]  # z-coordinates align
            ):
                # Check x and y overlap between the bottom of the cuboid and the top of the supporting cuboid
                x_overlap = (
                    cuboid.position[0] < other.position[0] + other.dimensions[0] and
                    cuboid.position[0] + cuboid.dimensions[0] > other.position[0]
                )
                y_overlap = (
                    cuboid.position[1] < other.position[1] + other.dimensions[1] and
                    cuboid.position[1] + cuboid.dimensions[1] > other.position[1]
                )
                if x_overlap and y_overlap:
                    return True  # The cuboid is supported by this other cuboid

        return False  # No support found


    for cuboid in cuboids:
        placed = False
        # Generate all possible positions for placement with fractional increments
        possible_positions = []
        step_size = 0.1  # Define the granularity for floating-point positions

        x_positions = np.arange(0, container_bounds[0] - cuboid.dimensions[0] + step_size, step_size)
        y_positions = np.arange(0, container_bounds[1] - cuboid.dimensions[1] + step_size, step_size)
        z_positions = np.arange(0, container_bounds[2] - cuboid.dimensions[2] + step_size, step_size)

        for x in x_positions:
            for y in y_positions:
                for z in z_positions:
                    possible_positions.append((x, y, z))
        
        # Sort positions by their z-coordinate (min-z heuristic)
        possible_positions.sort(key=lambda pos: pos[2])

        # Try to place the cuboid in the sorted positions
        for position in possible_positions:
            cuboid.position = np.array(position)
            if (
                np.all(0 <= cuboid.position) and
                np.all(cuboid.position + cuboid.dimensions <= container_bounds) and
                not any(is_overlap(cuboid, p) for p in packed_cuboids) and
                is_stable(cuboid)  # Ensure the cuboid is stable
            ):
                packed_cuboids.append(Cuboid(cuboid.position, cuboid.dimensions))
                placed = True
                break
        
        if not placed:
            print(f"Cuboid {cuboid.dimensions} could not be placed.")

    return packed_cuboids




def visualize_packing(container_dimensions, packed_cuboids):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Draw the container
    cx, cy, cz = container_dimensions
    container_vertices = [
        [0, 0, 0], [cx, 0, 0], [cx, cy, 0], [0, cy, 0],
        [0, 0, cz], [cx, 0, cz], [cx, cy, cz], [0, cy, cz]
    ]
    edges = [
        [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]
    ]
    for edge in edges:
        ax.add_collection3d(Poly3DCollection([[container_vertices[i] for i in edge]], alpha=0.1, color='blue'))

    # Draw cuboids
    for cuboid in packed_cuboids:
        vertices = cuboid.get_vertices()
        edges = [
            [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]
        ]
        color = [random.randint(0, 255) for _ in range(3)]
        color = [c / 255 for c in color]
        for edge in edges:  
            ax.add_collection3d(Poly3DCollection([[vertices[i] for i in edge]], alpha=0.5, color=color))

    # ax.set_xlim(0, container_dimensions[0])
    # ax.set_ylim(0, container_dimensions[1])
    # ax.set_zlim(0, container_dimensions[2])
    plt.show()

# Example Usage
if __name__ == "__main__":
    container = [1,1,1]  # Dimensions of the container
    max_cuboids = 32
    num_samples=8   
    all_trajectories=[]
    for i in range(num_samples):
        cuboids = generate_cuboids(container, max_cuboids)
        packed = pack_cuboids(container, cuboids)
        temp_cuboids=[]
        for item in packed:
            temp_cuboids.append([item.position,item.dimensions])
        all_trajectories.append(np.array(temp_cuboids))
    visualize_packing(container, packed)
    exit()
    test_split=0.3
    seed=42
    train,test=train_test_split(all_trajectories,test_size=test_split,random_state=seed)
    with open("train_greedy_upto_32_100k.pickle","wb")as outfile: 
        pickle.dump(train,outfile)
    with open("test_greedy_upto_32_100k.pickle","wb")as outfile2: 
        pickle.dump(test,outfile2)