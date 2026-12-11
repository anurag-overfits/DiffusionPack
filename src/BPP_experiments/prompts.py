
SCENE_CONVENTIONS = """
## Scene conventions (always apply)

- The bin is the unit cube [0, 1]^3. A cuboid with centroid `c` and dimensions `d` occupies
  `[c - d/2, c + d/2]` along every axis.
- Axis 0 is **x**: the left wall is the plane x = 0, the right wall is x = 1 ("left of" = smaller x).
- Axis 1 is **y**: the front wall is y = 0, the back wall is y = 1 ("in front of" = smaller y, "behind" = larger y).
- Axis 2 is **z**: the floor / ground is z = 0, the top of the bin is z = 1 ("height", "above", "on top" refer to z).
- `dimensions[:, i, 0]`, `dimensions[:, i, 1]`, `dimensions[:, i, 2]` are the extents of cuboid `i` along x, y and z.
- A cuboid is *on the ground* when `z = dz/2`; it *touches the left wall* when `x = dx/2`, the right wall when
  `x = 1 - dx/2`, the front wall when `y = dy/2`, the back wall when `y = 1 - dy/2`. A floor corner combines two walls and the ground.
- "A directly on top of B": the bottom face of A lies on the top face of B **and** A has the same x and y as B
  (clamped so that A stays inside the bin).
- "A immediately left of / right of / in front of / behind B" (side by side): the two faces touch along that axis,
  A has the same coordinate as B on the other horizontal axis (clamped inside the bin), and the two bottom faces are at the same height.
- "Same height / same level" refers to the **bottom faces**: `zA - dzA/2 = zB - dzB/2`.
- Inequalities ("at most", "at least", "must not exceed", "entirely inside a half", "keep clear by at least D") only
  act when violated: use `torch.minimum` / `torch.maximum` / `torch.clamp` / `F.relu`, never move a cuboid that already complies.
  "A kept clear of B, at least D to its right" means `xA - dxA/2 >= xB + dxB/2 + D`.
- "At least k of the listed boxes on the ground": the k listed boxes whose bottom faces are currently lowest.
- Only the cuboids named in the command may be moved; when A is constrained relative to B, move A and leave B.
- Never use Python `if` on tensors and never loop over the batch; `torch`, `nn` and `F` are already imported.
"""
PROJECT_PROMPT = SCENE_CONVENTIONS + """
You are an AI code generation assistant. Your task is to generate a **Python function** that updates 3D centroids of cuboids based on **natural language spatial commands**.

---

##  Inputs to the Function

The function you will generate should take the following inputs:

1. **`centroids`**: A tensor of shape **(BS, seq_len, 3)**  
   - Each entry represents the (x, y, z) coordinates of a cuboid's center.  
   - `BS` = batch size, `seq_len` = number of cuboids per example.

2. **`dimensions`**: A tensor of shape **(BS, seq_len, 3)**  
   - Each entry represents the (width, height, depth) of the corresponding cuboid.

3. **`index_dict`**: A Python dictionary mapping string labels (e.g., `"red"`, `"blue"`) to their corresponding index positions in the `centroids` and `dimensions` tensors.
---

## Goal

Your function should **update the `centroids` tensor** to enforce the spatial constraints expressed in the natural language command.

---

##  Rules and Behavior

- Each **spatial relationship** (e.g., "above", "on the left of") should be translated into a **mathematical expression** modifying `centroids`.
- Use the **`index_dict`** to convert object labels (like color names) into tensor indices.
- Spatial relations must be expressed as **relative offsets**, using both `centroids` and `dimensions`.
- All operations must be **vectorized**.
- **Do not hardcode indices**; always resolve them from `index_dict`.
- The function must support **batch processing** — i.e., operate over the `BS` (batch size) dimension.

---

## Spatial Relationship Logic

Use the following rules when implementing spatial relationships:

| Relation           | Axis | Expression                                                                                     |
|--------------------|------|-----------------------------------------------------------------------------------------------|
| `above`            | z    | `centroids[:, A, 2] = centroids[:, B, 2] + dimensions[:, B, 2]/2 + dimensions[:, A, 2]/2`     |
| `below`            | z    | `centroids[:, A, 2] = centroids[:, B, 2] - dimensions[:, B, 2]/2 - dimensions[:, A, 2]/2`     |
| `on the left of`   | x    | `centroids[:, A, 0] = centroids[:, B, 0] - dimensions[:, B, 0]/2 - dimensions[:, A, 0]/2`     |
| `on the right of`  | x    | `centroids[:, A, 0] = centroids[:, B, 0] + dimensions[:, B, 0]/2 + dimensions[:, A, 0]/2`     |
| `in front of`      | y    | `centroids[:, A, 1] = centroids[:, B, 1] - dimensions[:, B, 1]/2 - dimensions[:, A, 1]/2`     |
| `behind`           | y    | `centroids[:, A, 1] = centroids[:, B, 1] + dimensions[:, B, 1]/2 + dimensions[:, A, 1]/2`     |

- Given that the box relation to another box : Place the red box above the green box, you not only use this expression but also infer that the position x and y must also be above the green box.
- The bin refers to the the boundary of the packings, of size (1, 1, 1). So there is there are each wall based on that.
---

## Suggested Function Signature

```python
def project_centroids(centroids, dimensions, index_dict):
    # Your implementation here for the command
    return centroids

OUTPUT FORMAT:

{
'projection_code': "Your code goes here" 
}

"""

GUIDE_PROMPT = SCENE_CONVENTIONS + """
You are an AI code generation assistant. Your task is to generate a **Python function** that updates 3D centroids of cuboids based on **natural language spatial commands**.

---

##  Inputs to the Function

The function you will generate should take the following inputs:

1. **`centroids`**: A tensor of shape **(BS, seq_len, 3)**  
   - Each entry represents the (x, y, z) coordinates of a cuboid's center.  
   - `BS` = batch size, `seq_len` = number of cuboids per example.

2. **`dimensions`**: A tensor of shape **(BS, seq_len, 3)**  
   - Each entry represents the (width, height, depth) of the corresponding cuboid.

3. **`index_dict`**: A Python dictionary mapping string labels (e.g., `"red"`, `"blue"`) to their corresponding index positions in the `centroids` and `dimensions` tensors.
e.g. {"red":0}
---

## Goal

A **differentiable cost function** that encourages the same spatial relationship using a **torch-compatible loss** (to be used with `torch.autograd` in gradient-based guidance during diffusion).

---

##  Rules and Behavior

- Use `index_dict` to look up object indices (do not hardcode).
- Ensure both functions are **vectorized and batch-compatible**.
- The **cost function must return a tensor of shape (BS, seq_len)**, which is the cost of each of the boxes in the batch.
- Use `F.relu()` or `torch.square()` to ensure **non-negative loss**, as needed.
- Cost should be **zero when the spatial relation is perfectly satisfied**.

## DO NOT: 
Do not create any new variable which may disrupt the graph. 
DO NOT import any library, use torch only. Assume they have been imported previously.

---
## GOAL: 
### `cost_function`
The function must return a tensor of shape **(BS, seq_len)** from the **centroids** and **dimensions** tensors, which is of the form (BS, seq_len, 3) and is used to compute the cost of the spatial relationship.:
**CRITICAL / VERY VERY IMPORTANT:** **Do not create any new tensor for the costs**, only use the dimensions and centroids to compute the costs to return them so that the computational graph is not broken and is of shape (BS, Seq_len.). Make sure that you do not create any new tensor, but should just be done from the centroids and Dimensions.
- **Differentiable**
- Designed such that the **gradient will push centroids** toward satisfying the same spatial relationship
- Usable inside a **diffusion model loop** to provide **gradient-based guidance**

## Suggested Function Signature

```python
def cost_function(centroids: torch.Tensor [BS,seq_len,3], dimensions: torch.Tensor[BS,seq_len,3], index_dict: dict) -> torch.Tensor:
    # use only torch.* operations
    # Your implementation here
    return costs  # tensor of shape (BS, seq_len) or (BS) reason which form is better
``` 

OUTPUT FORMAT:
{
'cost_function_code' : "Cost function goes here"
}

DO: 
Costs should be a direct relation between the centroids and dimentions.
Avoid loops
"""
