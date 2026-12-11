import time
import yaml
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple, List
from BPP_experiments.models.ddim import DDIM
from BPP_experiments.models.diffusion import DDPM
from BPP_experiments.inference.projections import resolve_support_and_project, resolve_support_and_project_vectorized
from BPP_experiments.inference.projections import (
    ProjectionsThroughEMS,
    ProjectionsThroughEMSVectorized,
    ProjectionsThroughPoints,
    ProjectionsThroughPointsAllCorners,
    ProjectionVanilla,
)
from BPP_experiments.models.model_DiT import CuboidDiTDenoiser
from BPP_experiments.models.config import DiTConfig
from BPP_experiments.config import COLORS_CUBOIDS, LLMConfig, color_to_index
from BPP_experiments.models.diffusion import grid_search_eta


def run_inference(
    dimensions,
    model,
    guide,
    project_operator,
    cost_function,
    hard_constraints,
    inpainting_manager=None,
    sample_size: int = 256,
    device: str = "cuda",
    num_training_steps: int = 500,
    num_sampling_steps: int = 250,
    num_steps_projection: int = 1,
    apply_projection: bool = True,
    project_downward: bool = True,
    apply_inpainting: bool = True,
    diffusion_kwargs: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
    sampler_type: str = "ddim",
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Run inference pipeline and return results.

    Returns dictionary with keys:
      - predictions_list: list of [raw_predictions, projected_predictions] per timestep
      - final_predictions: final projected numpy array
      - packing_metrics: dict of computed metrics
      - selected_indices: indices returned by selection routine
      - best_index: the selected best index or NO_VALID_INDEX
      - model, scheduler, etc (if further inspection needed)
    """
    if diffusion_kwargs is None:
        diffusion_kwargs = {
            "clipping": True,
            "clip_min": 0,
            "clip_max": 1,
            "eta": 0.001,
            "apply_guide": False,
            "num_guide_steps": 20,
        }

    if seed is not None:
        import numpy as np
        import random

        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    g_cuda = torch.Generator(device=device)

    sampler_type = sampler_type.lower()
    if sampler_type == "ddim":
        scheduler = DDIM(
            generator=g_cuda, schedule="cosine", num_training_steps=num_training_steps, eta=0.0
        )
    elif sampler_type == "ddpm":
        scheduler = DDPM(
            generator=g_cuda, schedule="cosine", num_training_steps=num_training_steps
        )
    else:
        raise ValueError(f"sampler_type must be 'ddim' or 'ddpm', got {sampler_type!r}")
    scheduler.set_inference_timesteps(num_sampling_steps)

    dimensions = dimensions.to(device)

    # override to empty inpainting for now; can accept external constraints later
    inpaint_constraints = {}

    # --------------------
    # Prepare batched tensors for sampling
    # --------------------
    dimensions = dimensions.repeat(sample_size, 1, 1)  # (sample_size, n_boxes, 3)
    noisy_centroids = torch.randn_like(dimensions).to(device)

    predictions_list: List[Any] = []

    for i in reversed(range(num_sampling_steps)):
        print("Sampling step:", i)
        # if i < 1:
        #     diffusion_kwargs["apply_guide"] = False
        # The model AND the scheduler both expect timesteps on the training-step
        # scale (prod_alphas is indexed by training timestep). scheduler.time_steps,
        # populated by set_inference_timesteps, holds the training-scale timestep for
        # each inference step; index it by the descending loop position so the model
        # input and the scheduler's alpha schedule stay consistent.
        step_pos = num_sampling_steps - 1 - i  # 0-based position in time_steps (high->low t)
        t_train = int(scheduler.time_steps[step_pos])
        # Previous step's training-scale timestep (for intermediate guide refinements).
        t_train_prev = (
            int(scheduler.time_steps[step_pos + 1]) if step_pos + 1 < num_sampling_steps else 0
        )
        # Model forward
        if not diffusion_kwargs.get("apply_guide",False):
            with torch.inference_mode():
                with torch.no_grad():
                    with torch.amp.autocast(
                        "cuda", enabled=(device.startswith("cuda")), dtype=torch.float16
                    ):
                        t_in=torch.tensor([t_train], device=device)
                        noise_pred = model(noisy_centroids, dimensions, t_in)

            # Optionally disable guide for last steps

            noisy_centroids = scheduler.step(
                torch.tensor(t_train).to(device),
                noisy_centroids,
                noise_pred,
                dimensions,
                guide,
                cost_function,
                **diffusion_kwargs,
            )
        else:
            for j in range(diffusion_kwargs.get("num_guide_steps",1)):
                with torch.inference_mode():
                    with torch.no_grad():
                        with torch.amp.autocast(
                            "cuda", enabled=(device.startswith("cuda")), dtype=torch.float16
                        ):
                            t_in=torch.tensor([t_train], device=device)
                            noise_pred = model(noisy_centroids, dimensions, t_in)


                if j==diffusion_kwargs.get("num_guide_steps",1)-1:
                    pred_prev_sample = scheduler.step(
                            torch.tensor(t_train).to(device),
                            noisy_centroids,
                            noise_pred,
                            dimensions,
                            guide,
                            cost_function,
                            **diffusion_kwargs,
                        )
                else:
                    pred_prev_sample = scheduler.step(
                            torch.tensor(t_train_prev).to(device),
                            noisy_centroids,
                            noise_pred,
                            dimensions,
                            guide,
                            cost_function,
                            **diffusion_kwargs,
                        )
                guide_value=guide.compute_gradient(cost_function,pred_prev_sample,dimensions)
                noise = torch.randn(noise_pred.shape, generator=scheduler.generator, device=device, dtype=noise_pred.dtype)
                variance = (scheduler._get_variance(torch.tensor(t_train).to(device)) ** 0.5) * noise
                if diffusion_kwargs.get("eta_grid_search"):
                    # the shape of the eta_tensor should be BS,1,1 to enable proper broadcasting
                    eta_tensor=grid_search_eta(diffusion_kwargs,guide_value.shape[0])
                    eta_tensor=eta_tensor.to(pred_prev_sample.device)
                    pred_prev_sample=pred_prev_sample- eta_tensor*variance*guide_value+ variance
                else:
                    pred_prev_sample=pred_prev_sample- diffusion_kwargs.get("eta",0.1)*variance*guide_value+ variance     

            noisy_centroids = pred_prev_sample
  
        with torch.inference_mode():
            # Store the raw predictions
            predicted_centroids = noisy_centroids.clone()
            predictions = torch.cat(
                [predicted_centroids.unsqueeze(-2), dimensions.unsqueeze(-2)], dim=-2
            ).squeeze(0)

            # Inpainting
            code_str=hard_constraints
            if apply_inpainting and code_str is not None:
                print("Applying inpainting")
                noisy_centroids = inpainting_manager.update_centroids(
                    noisy_centroids, dimensions,  color_to_index, code_str
                )

            # Projection at final stages
            if apply_projection and i < num_steps_projection:
                start_time = time.time()
                noisy_centroids, placed_mask = project_operator.project_cuboids_2(
                    noisy_centroids.clone(), dimensions.clone(), inpaint_constraints
                )
                end_time = time.time()
                if debug: 
                    print(
                        f"Projection operator took {end_time - start_time:.4f} seconds"
                    )
            else:
                # If not projected here keep a placed_mask (all ones) to avoid unbound later
                placed_mask = torch.ones(
                    size=(noisy_centroids.shape[:2]), device=noisy_centroids.device
                ).bool()

            # Potential downward resolve at the end
            if i == 0 and project_downward:
                print("projecting downward")
                noisy_centroids,placed_mask = resolve_support_and_project_vectorized(
                    noisy_centroids.clone(),
                    dimensions.clone(),
                    placed_mask,
                    xy_overlap_tolerance=0.01,
                )

            predictions_projected = torch.cat(
                [noisy_centroids.unsqueeze(-2), dimensions.unsqueeze(-2)], dim=-2
            ).squeeze(0)

            predictions_list.append(
                [
                    predictions.cpu(),
                    predictions_projected.cpu(),
                ]
            )

    return predictions_list,placed_mask


def get_projection_operator(
    projection_method: str,
    projection_all_corners: bool = False,
    use_vectorized_ems: bool = False,
) -> Any:
    available_projection_methods = ["CP", "EP", "EMS", "None"]
    if projection_method not in available_projection_methods:
        raise ValueError(
            f"available projection methods: {available_projection_methods}"
        )

    if projection_method == "EMS":
        # Vectorized variant batches placement across samples (much faster on GPU);
        # max_ems=None keeps the exact algorithm (parity with the per-sample one).
        return ProjectionsThroughEMSVectorized(max_ems=None) if use_vectorized_ems \
            else ProjectionsThroughEMS()
    elif projection_method == "None":
        return ProjectionVanilla()
    else:
        if projection_all_corners:
            return ProjectionsThroughPointsAllCorners(projection_method)
        else:
            return ProjectionsThroughPoints(projection_method)
        

def stabilize_packing(centroids, dims, placed_mask, metrics, max_iters=5, support_threshold=0.6, xy_overlap_tolerance=0.05):
    """
    Iteratively removes unstable cuboids and re-projects the packing until all are stable or max_iters is reached.
    Returns updated centroids, placed_mask, and support_area_metric.
    """
    support_area_metric = metrics.calculate_support_area_metric(
        centroids, dims, placed_mask
    )[1]

    stable_mask = support_area_metric > support_threshold
    final_mask = torch.where((placed_mask == True) & (stable_mask == False), True, False)
    # project initially to resolve support
    centroids, placed_mask = resolve_support_and_project_vectorized(
            centroids, dims, placed_mask, xy_overlap_tolerance=xy_overlap_tolerance
        )

    iter_count = 0
    while final_mask.any():
        iter_count += 1
        if iter_count > max_iters:
            print("Warning: max iterations reached, packing may not be fully stable")
            break
        # Remove floating/unstable cuboids
        print(f"Iteration {iter_count}")
        placed_mask = placed_mask & stable_mask

        # Re-project everything downwards
        centroids, placed_mask = resolve_support_and_project_vectorized(
            centroids, dims, placed_mask, xy_overlap_tolerance=xy_overlap_tolerance
        )
        # Recompute support metric and masks
        support_area_metric = metrics.calculate_support_area_metric(
            centroids, dims, placed_mask
        )[1]
        stable_mask = support_area_metric > support_threshold
        final_mask = torch.where((placed_mask == True) & (stable_mask == False), True, False)
    return centroids, placed_mask, support_area_metric
        
def load_model(
    ckpt_dir: str,
    ckpt_path: str,
    device: str = "cuda",
) -> Any:
    """
    Loads model, applies config updates from ckpt_dir/config.yaml if present,
    moves to device and sets eval mode.
    """
    # Load config.yaml if present and update model config
    config=DiTConfig()
    try:
        with open(f"{ckpt_dir}/config.yaml", "r") as f:
            loaded_config = yaml.safe_load(f)
        if "model_config" in loaded_config:
            for k, v in loaded_config["model_config"].items():
                setattr(config, k, v)
    except FileNotFoundError:
        print(f"No config.yaml found in {ckpt_dir}, using DiTConfig defaults.")

    model = CuboidDiTDenoiser(config=config)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    # compile is optional and may not exist in older torch; keep safe call
    try:
        model.compile()
    except Exception:
        pass

    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.set_grad_enabled(False)
    return model
