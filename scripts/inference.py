import os
import time
import torch
torch.cuda.empty_cache()
import torch.nn as nn
from torch.utils.data import DataLoader
# BPP experiments imports
from BPP_experiments.data import CuboidDataset, collate_fn
from BPP_experiments.models.config import DiTConfig
from BPP_experiments.inference.guide import InPaintManager, CustomCostGuideManager
from BPP_experiments.inference.metrics import PackingMetrics, select_best_configurations
from BPP_experiments.config import COLORS_CUBOIDS
from BPP_experiments.util import plot_cuboids_pretty_plotly
from BPP_experiments.inference.inference_utils import (
    stabilize_packing,
    run_inference,
    load_model,
    get_projection_operator,
)


# --------------------
# Configs
# --------------------
SEED = 42
DEVICE = "cuda"

random_length = False
SAMPLE_SIZE = 512 # number of samples to generate for the given
NUM_TRAINING_STEPS = 500
NUM_STEPS_PROJECTION = 1
SAMPLER_TYPE = "ddim"  # "ddim" (deterministic) or "ddpm" (stochastic)
# DDIM converges well in fewer steps; DDPM needs the full stochastic trajectory.
NUM_SAMPLING_STEPS = 100 if SAMPLER_TYPE == "ddim" else 250


import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--ckpt", default="ckpt/32_final/32_final.pth", help="checkpoint .pth (its config.yaml is read from the same folder)")
_ap.add_argument("--data", default="benchmarks/RSD_32_seed42.pickle", help="dataset / benchmark .pickle")
_args = _ap.parse_args()
CKPT_PATH = os.path.abspath(_args.ckpt)
CKPT_DIR = os.path.dirname(CKPT_PATH)
FILE_PATH = os.path.abspath(_args.data)
PROJECTION_METHOD = "EMS"  # can be CP, EMS, EP and None
USE_VECTORIZED_EMS = True  # if PROJECTION_METHOD=="EMS", use the batched/vectorized operator (faster on GPU)
PROJECT_ALL_CORNERS = False
APPLY_PROJECTION = True
PROJECT_DOWNWARD_AT_END = False
APPLY_INPAINTING = False
APPLY_GUIDE = False

# override to empty inpainting for now; can accept external constraints later
inpaint_constraints = {5: {"x": 0.4, "y": 0.35, "z": 0.2}}

diffusion_kwargs = {
    "clipping": True,
    "clip_min": 0,
    "clip_max": 1,
    "eta": 0.001,
    "apply_guide": APPLY_GUIDE,
    "num_guide_steps": 20,
}


if SEED is not None:
    import numpy as np
    import random


    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


dataset = CuboidDataset(FILE_PATH, random_length=random_length)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=collate_fn)
g_cuda = torch.Generator(device=DEVICE)

model_config = DiTConfig()
model = load_model(CKPT_DIR, CKPT_PATH, device=DEVICE)


inpaint_manager = InPaintManager()
guide = CustomCostGuideManager()
project_operator = get_projection_operator(
    PROJECTION_METHOD, PROJECT_ALL_CORNERS, use_vectorized_ems=USE_VECTORIZED_EMS
)

metrics = PackingMetrics()
cost_function = None

# --------------------
# Get requested data point from loader (sample_number)
# --------------------
sample_number = 22
iter_loader = iter(dataloader)
for _ in range(sample_number - 1):
    try:
        next(iter_loader)
    except StopIteration:
        raise IndexError(f"sample_number {sample_number} exceeds dataset length")
orig_centroids, dimensions, _ = next(iter_loader)

# visualize the packing beforehand
# plot_cuboids_pretty_plotly(
#     orig_centroids.squeeze(0).cpu().numpy(),
#     dimensions.squeeze(0).cpu().numpy(),
#     colors=COLORS_CUBOIDS,
#     show_container=True,
# )
# import ipdb; ipdb.set_trace()
dimensions = dimensions.to(DEVICE)


# get the results
start_time = time.time()
predictions_list, placed_mask = run_inference(
    dimensions=dimensions,
    model=model,
    guide=guide,
    project_operator=project_operator,
    cost_function=cost_function,
    hard_constraints="none",
    sample_size=SAMPLE_SIZE,
    device=DEVICE,
    num_training_steps=NUM_TRAINING_STEPS,
    num_sampling_steps=NUM_SAMPLING_STEPS,
    num_steps_projection=NUM_STEPS_PROJECTION,
    apply_projection=APPLY_PROJECTION,
    project_downward=PROJECT_DOWNWARD_AT_END,
    apply_inpainting=APPLY_INPAINTING,
    diffusion_kwargs=diffusion_kwargs,
    seed=SEED,
    sampler_type=SAMPLER_TYPE,
    debug=True,
)


# --------------------
# Metrics & Selection
# --------------------
# final predictions (projected) are at last appended entry (index num_sampling_steps-1)
final_predictions = predictions_list[NUM_SAMPLING_STEPS - 1][1]
centroids = final_predictions[:, :, 0, :]
dims = final_predictions[:, :, 1, :]


# Usage:
# import ipdb; ipdb.set_trace()
placed_mask = placed_mask.to('cpu')
centroids, placed_mask, support_area_metric = stabilize_packing(
    centroids, dims, placed_mask, metrics
)



packing_density_metric = metrics.calculate_UR(
    centroids, dims, placed_mask
)

indices, stable_packing_found = select_best_configurations(
    support_area_metric,
    packing_density_metric,
    placed_mask=placed_mask,
    support_threshold=0.6,
    num_packings=32,
)

end_time = time.time()
print("Time taken is ", (end_time - start_time))

NO_VALID_INDEX = -100
best_index = indices[-1] if len(indices) > 0 else NO_VALID_INDEX

print("Selection indices:", indices)
print("Best index:", best_index)

INDEX = best_index
import ipdb; ipdb.set_trace()
plot_cuboids_pretty_plotly(
    centroids[INDEX][placed_mask[INDEX]],
    dims[INDEX][placed_mask[INDEX]],
    colors=COLORS_CUBOIDS,
    show_container=True,
)
