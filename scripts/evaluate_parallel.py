import os
import time
import argparse
import torch
import numpy as np
import random
import yaml
import traceback
import sys

from torch.utils.data import DataLoader

from BPP_experiments.data import *
from BPP_experiments.models.diffusion import *
from BPP_experiments.models.ddim import DDIM
from BPP_experiments.util import *
from BPP_experiments.models.config import DiTConfig
from BPP_experiments.inference.guide import (
    InPaintManager,
    CostGuideManager,
    CustomCostGuideManager,
)
from BPP_experiments.inference.projections import (
    ProjectionsThroughPoints,
    ProjectionsThroughPointsAllCorners,
    ProjectionsThroughEMS,
    ProjectionVanilla,
    resolve_support_and_project,
    resolve_support_and_project_vectorized,
)
from BPP_experiments.inference.metrics import PackingMetrics, select_best_configurations
from BPP_experiments.inference.inference_utils import stabilize_packing, get_projection_operator
from BPP_experiments.models.model_DiT import CuboidDiTDenoiser
import wandb


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="Path to checkpoint .pth")
    p.add_argument("--data", required=True, help="Path to dataset .pickle")
    p.add_argument("--SEED", required=True, type=int, help="seed")
    p.add_argument(
        "--device",
        default="cuda:0",
        help='e.g. "cuda:0" (use CUDA_VISIBLE_DEVICES to pin)',
    )
    p.add_argument("--run_name", default=None, help="W&B run name")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument(
        "--wandb_mode", default="offline", choices=["online", "offline", "disabled"]
    )
    p.add_argument("--sample_size", type=int, default=512)
    p.add_argument("--num_training_steps", type=int, default=500)
    p.add_argument(
        "--num_sampling_steps",
        type=int,
        default=None,
        help="Defaults to 100 for ddim and 250 for ddpm if not set.",
    )
    p.add_argument("--num_steps_projection", type=int, default=1)
    p.add_argument(
        "--sampler_type",
        default="ddim",
        choices=["ddim", "ddpm"],
        help="ddim (deterministic) or ddpm (stochastic). Evaluation runs no "
        "preferences, so ddim is the default.",
    )
    p.add_argument(
        "--projection_method", default="EMS", choices=["CP", "EP", "EMS", "None"]
    )
    p.add_argument(
        "--use_vectorized_ems",
        action="store_true",
        default=True,
        help="When projection_method==EMS, use the batched/vectorized operator "
        "(much faster on GPU).",
    )
    p.add_argument(
        "--no_vectorized_ems",
        dest="use_vectorized_ems",
        action="store_false",
        help="Disable vectorized EMS; fall back to the per-sample operator.",
    )
    p.add_argument("--apply_projection", action="store_true", default=True)
    p.add_argument("--projection_all_corners", action="store_true", default=False)
    p.add_argument("--project_downward", action="store_true", default=False)
    p.add_argument("--apply_inpainting", action="store_true", default=False)
    p.add_argument(
        "--compile",
        action="store_true",
        default=False,
        help="Enable torch.compile(); disable if RAM is tight with heavy parallelism",
    )
    return p.parse_args()


def set_wandb(mode, name, cfg):
    try:
        if mode == "disabled":
            os.environ["WANDB_MODE"] = "disabled"
            return None
        if mode == "offline":
            os.environ["WANDB_MODE"] = "offline"
        os.environ.setdefault("WANDB__SERVICE_WAIT", "300")
        return wandb.init(project="BPP_ablations", config=cfg, name=name, reinit=False)
    except Exception as e:
        print(f"Warning: W&B initialization failed: {e}")
        return None

def _safe_avg(values):
    return sum(values) / max(len(values), 1)

def main():
    try:
        args = parse_args()
        print(f"Starting evaluation with:")
        print(f"  Checkpoint: {args.ckpt}")
        print(f"  Dataset: {args.data}")
        print(f"  Device: {args.device}")
        print(f"  Run name: {args.run_name}")
        SEED = args.SEED
        # --- determinism / threads; prevents CPU thrash across many procs
        np.random.seed(SEED)
        random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = True

        DEVICE = args.device  # expect "cuda:0" inside a masked environment
        SAMPLE_SIZE = args.sample_size
        NUM_TRAINING_STEPS = args.num_training_steps
        # DDIM converges well in fewer steps; DDPM needs the full stochastic
        # trajectory. Honor an explicit --num_sampling_steps, else pick by sampler.
        if args.num_sampling_steps is not None:
            NUM_SAMPLING_STEPS = args.num_sampling_steps
        else:
            NUM_SAMPLING_STEPS = 100 if args.sampler_type == "ddim" else 250
        print(f"Sampling steps: {NUM_SAMPLING_STEPS}")
        NUM_STEPS_PROJECTION = args.num_steps_projection
        apply_projection = args.apply_projection
        apply_inpainting = args.apply_inpainting
        projection_method = args.projection_method
        project_downward = args.project_downward
        if projection_method == "None":
            project_downward = False  # saves from projecting downward twice

        random_length = False

        diffusion_kwargs = {
            "clipping": True,
            "clip_min": 0,
            "clip_max": 1,
            "eta": 0.001,
            "apply_guide": False,
            "num_guide_steps": 20,
        }
        cost_function = None

        # --- Check if files exist
        if not os.path.exists(args.ckpt):
            raise FileNotFoundError(f"Checkpoint file not found: {args.ckpt}")
        if not os.path.exists(args.data):
            raise FileNotFoundError(f"Dataset file not found: {args.data}")

        # --- config.yaml taken from the checkpoint folder
        ckpt_path = os.path.abspath(args.ckpt)
        ckpt_dir = os.path.dirname(ckpt_path) or "."
        config = DiTConfig()
        cfg_yaml = os.path.join(ckpt_dir, "config.yaml")
        if os.path.isfile(cfg_yaml):
            print(f"Loading config from: {cfg_yaml}")
            with open(cfg_yaml, "r") as f:
                loaded_config = yaml.safe_load(f) or {}
            if "model_config" in loaded_config:
                for k, v in loaded_config["model_config"].items():
                    setattr(config, k, v)
        else:
            print(f"No config.yaml found at {cfg_yaml}, using default config")

        # --- dataset / loader
        file_path = os.path.abspath(args.data)
        print(f"Loading dataset from: {file_path}")
        dataset = CuboidDataset(file_path, random_length=random_length)
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        print(f"Dataset loaded. Number of samples: {len(dataset)}")

        # --- device & generator
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")

        print(f"CUDA devices available: {torch.cuda.device_count()}")
        print(f"Using device: {DEVICE}")
        g_cuda = torch.Generator(device=DEVICE)

        # --- model
        print("Loading model...")
        model = CuboidDiTDenoiser(config=config)
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
        if args.compile:
            print("Compiling model...")
            model = torch.compile(model)
        model.to(DEVICE).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        torch.set_grad_enabled(False)
        print("Model loaded successfully")

        # --- scheduler
        if args.sampler_type == "ddim":
            scheduler = DDIM(
                generator=g_cuda,
                schedule="cosine",
                num_training_steps=NUM_TRAINING_STEPS,
                eta=0.0,
            )
        else:
            scheduler = DDPM(
                generator=g_cuda,
                schedule="cosine",
                num_training_steps=NUM_TRAINING_STEPS,
            )
        print(f"Using {args.sampler_type.upper()} sampler")
        scheduler.set_inference_timesteps(NUM_SAMPLING_STEPS)

        # --- helpers
        inpaint_manager = InPaintManager()
        guide = CustomCostGuideManager()
        project_operator = get_projection_operator(
            projection_method,
            projection_all_corners=args.projection_all_corners,
            use_vectorized_ems=args.use_vectorized_ems,
        )

        metrics = PackingMetrics()

        # --- aggregates
        support_aggregate, density_aggregate, ur_aggregate = [], [], []
        total_time_aggregate, projection_time_aggregate, avg_time, avg_cuboids = (
            [],
            [],
            [],
            [],
        )
        stable_packings = 0
        inpaint_constraints = {}

        # --- W&B
        run_name = args.run_name or (
            os.path.splitext(os.path.basename(args.data))[0]
            + "__"
            + os.path.splitext(os.path.basename(args.ckpt))[0]
        )
        wb = set_wandb(
            args.wandb_mode,
            run_name,
            {
                "checkpoint_file": os.path.basename(args.ckpt),
                "input_file": os.path.basename(args.data),
            },
        )

        print(f"Starting inference on {len(dataset)} samples...")
        count = 0
        with torch.inference_mode():
            for idx, datapoint in enumerate(dataloader):
                if count > 10:
                    break
                count += 1
                try:
                    t_metrics_start = time.perf_counter()
                    sample_start = time.perf_counter()
                    projection_time_this_sample = 0.0
                    print(f"Processing datapoint {idx + 1}/{len(dataset)}")

                    dimensions = datapoint[1].to(DEVICE)
                    noisy_centroids = torch.randn_like(dimensions, device=DEVICE)

                    # Repeat for batch generation
                    dimensions_rep = dimensions.repeat(SAMPLE_SIZE, 1, 1)
                    noisy_centroids = noisy_centroids.repeat(SAMPLE_SIZE, 1, 1)

                    # Denoising loop
                    for i in reversed(range(NUM_SAMPLING_STEPS)):
                        # Both the model and the scheduler expect a training-scale
                        # timestep (prod_alphas is indexed by training timestep).
                        # scheduler.time_steps holds those values per inference step.
                        step_pos = NUM_SAMPLING_STEPS - 1 - i
                        t_train = int(scheduler.time_steps[step_pos])
                        with torch.no_grad(), torch.amp.autocast(
                            "cuda", enabled=True, dtype=torch.float16
                        ):
                            noise_pred = model(
                                noisy_centroids,
                                dimensions_rep,
                                torch.tensor(t_train).unsqueeze(0).to(DEVICE),
                            )

                        noisy_centroids = scheduler.step(
                            torch.tensor(t_train).to(DEVICE),
                            noisy_centroids,
                            noise_pred,
                            dimensions_rep,
                            guide,
                            cost_function,
                            **diffusion_kwargs,
                        )

                        if apply_projection and i < NUM_STEPS_PROJECTION:
                            print(f"  Applying projection at step {i}...")
                            t0 = time.perf_counter()
                            noisy_centroids, placed_mask = (
                                project_operator.project_cuboids_2(
                                    noisy_centroids.clone().detach(),
                                    dimensions_rep.clone().detach(),
                                    inpaint_constraints,
                                )
                            )
                            projection_time_this_sample += time.perf_counter() - t0
                        else:
                            placed_mask = torch.ones(
                            size=(noisy_centroids.shape[:2]), device=noisy_centroids.device
                            ).bool()
                        if i == 0 and project_downward:
                            noisy_centroids, placed_mask = resolve_support_and_project_vectorized(
                                noisy_centroids.clone(),
                                dimensions_rep.clone(),
                                placed_mask,
                                xy_overlap_tolerance=0.01,
                            )

                    # Final predictions & metrics
                    centroids = noisy_centroids
                    dims = dimensions_rep
                    centroids, placed_mask, support_area_metric = stabilize_packing(
                        centroids, dims, placed_mask, metrics
                    )
                    support_metric = metrics.calculate_support_area_metric(
                        centroids, dims, placed_mask
                    )[1]
                    density_metric = metrics.calculate_packing_density(
                        centroids, dims, placed_mask
                    )
                    UR_metric = metrics.calculate_UR(centroids, dims, placed_mask)

                    best_indices, stable_found = select_best_configurations(
                        support_metric,
                        UR_metric,
                        placed_mask=placed_mask,
                        support_threshold=0.6,
                        num_packings=64,
                    )
                    best_indices1, stable_found1 = select_best_configurations(
                        support_metric, density_metric, support_threshold=0.6, num_packings=64
                    )
                    t_metrics_end = time.perf_counter()
                    metric_selection_time = t_metrics_end - t_metrics_start
                    print(
                        f"Time taken for one data point: {metric_selection_time:.4f} s"
                    )

                    if len(best_indices) == 0:
                        print(f"No valid configurations found for datapoint {idx + 1}")
                        continue

                    best_idx = best_indices[-1]
                    best_idx1 = best_indices1[-1]
                    no_of_cuboids = (placed_mask[best_idx] == 1).sum().item()

                    support_aggregate.append(support_metric[best_idx].mean().item())
                    density_aggregate.append(density_metric[best_idx1].item())
                    ur_aggregate.append(UR_metric[best_idx].item())
                    avg_time.append(metric_selection_time)
                    avg_cuboids.append(no_of_cuboids)

                    total_time_aggregate.append(time.perf_counter() - sample_start)
                    projection_time_aggregate.append(projection_time_this_sample)

                    # Log running metrics for this datapoint
                    if wb is not None:
                        try:
                            def _safe_avg(values):
                                return sum(values) / max(len(values), 1)

                            wandb.log({
                                "packing_density_envelope": _safe_avg(density_aggregate),
                                "UR": _safe_avg(ur_aggregate),
                                "num_cuboids": _safe_avg(avg_cuboids),
                            })
                        except Exception as e:
                            print(f"Warning: W&B logging failed for datapoint {idx + 1}: {e}")

                    if stable_found:
                        stable_packings += 1
                    
                    # --- log running averages every step ---
                    if wb is not None:
                        try:
                            wandb.log(
                                {
                                    "step": idx + 1,
                                    "support_area_mean_so_far": sum(support_aggregate) / len(support_aggregate),
                                    "packing_density_mean_so_far": sum(density_aggregate) / len(density_aggregate),
                                    "UR_mean_so_far": sum(ur_aggregate) / len(ur_aggregate),
                                    "avg_cuboids_so_far": sum(avg_cuboids) / len(avg_cuboids),
                                    "avg_time_per_datapoint_so_far": sum(avg_time) / len(avg_time),
                                    "projection_time_avg_so_far": sum(projection_time_aggregate) / len(projection_time_aggregate),
                                    "stable_packings_so_far": stable_packings,
                                }
                            )
                        except Exception as e:
                            print(f"Warning: W&B logging failed at step {idx + 1}: {e}")


                except Exception as e:
                    print(f"Error processing datapoint {idx + 1}: {e}")
                    print(traceback.format_exc())
                    continue

        def _safe_avg(values):
            return sum(values) / max(len(values), 1)

        avg_support = _safe_avg(support_aggregate)
        avg_density = _safe_avg(density_aggregate)
        avg_total_time = _safe_avg(total_time_aggregate)
        avg_proj_time = _safe_avg(projection_time_aggregate)
        avg_ur = _safe_avg(ur_aggregate)
        avg_sel_time = _safe_avg(avg_time)
        avg_cuboids_ = _safe_avg(avg_cuboids)

        if wb is not None:
            try:
                wandb.summary["Stable generations"] = stable_packings
                wandb.summary["avg_packing_density_envelope"] = avg_density
                wandb.summary["avg_support_area"] = avg_support
                wandb.summary["UR"] = avg_ur
                wandb.summary["Avg_cuboids"] = avg_cuboids_
                wandb.summary["avg_time_datapoint"] = avg_sel_time
                wandb.summary["Stable Packings"] = stable_packings
                wandb.finish()
            except Exception as e:
                print(f"Warning: W&B logging failed: {e}")

        print(f"\n=== Evaluation Complete ===")
        print(f"Number of stable generations: {stable_packings}")
        print(f"Average Support Area (best configs): {avg_support:.4f}")
        print(f"Average Packing Density (best configs): {avg_density:.4f}")
        print(f"Average UR metric (best configs): {avg_ur:.4f}")
        print(f"Average wall-clock time / sample: {avg_total_time:.3f} s")
        print(f"Average number of cuboids / sample: {avg_cuboids_:.1f}")
        print(
            f"Average time spent in projection operator / sample: {avg_proj_time:.3f} s"
        )

        return 0

    except Exception as e:
        print(f"Fatal error: {e}")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
