import os
import streamlit as st
import torch
import numpy as np

# LLM-based preferences require an OpenAI key. Without it the app still runs
# model inference + projection; only the soft/hard preference features are off.
OPENAI_AVAILABLE = bool(os.getenv("OPENAI_API_KEY"))

# Direct imports from your BPP_experiments package
from BPP_experiments.models.config import DiTConfig
from BPP_experiments.inference.metrics import PackingMetrics
from BPP_experiments.util import plot_cuboids_pretty_streamlit
from BPP_experiments.config import COLORS_CUBOIDS, LLMConfig, color_to_index,index_to_color
from BPP_experiments.constraints import LLMPrompt
from BPP_experiments.inference.inference_utils import (
    load_model,
    run_inference,
    get_projection_operator,
    stabilize_packing,
)
from BPP_experiments.util import generate_CSD, generate_RSD
from BPP_experiments.inference.metrics import PackingMetrics, select_best_configurations

if 'apply_inpainting' not in st.session_state:
    st.session_state.apply_inpainting = False


if 'diffusion_kwargs' not in st.session_state:
    st.session_state.diffusion_kwargs = {
        "clipping": True,
        "clip_min": 0,
        "clip_max": 1,
        "eta_default": 0.05,
        "apply_guide": False,
        "num_guide_steps": 20,
        "eta_grid_search": True,
        "eta_start": 1.0,
        "eta_end": 10.0,
        "grid_size":16
    }
    
# Define what happens when checkboxes change
def handle_soft_toggle(soft_constraints):
    if st.session_state.apply_soft:
        st.sidebar.success("Soft preferences ON ✅")
        apply_soft(soft_constraints)  # when True
    else:
        st.sidebar.warning("Soft preferences OFF ❌")
        disable_soft()  # when False


def handle_hard_toggle(hard_constraints):
    if st.session_state.apply_hard:
        st.sidebar.success("Hard preferences ON ✅")
        apply_hard(hard_constraints)  # when True
        st.session_state.apply_inpainting = True
    else:
        st.sidebar.warning("Hard preferences OFF ❌")
        disable_hard()  # when False
        st.session_state.apply_inpainting = False


# Constraint application
def apply_soft(soft_constraints):
    st.write("Applying soft preferences logic...")
    st.session_state.diffusion_kwargs['apply_guide'] = True
    cost_fn_response = guide.generate_code(soft_constraints)
    cost_fn_code_str = guide.extract_info(cost_fn_response)

    # Store for later display
    st.session_state.soft_code_str = cost_fn_code_str  

    st.session_state.cost_function = guide.get_cost_function(cost_fn_code_str)


def disable_soft():
    st.write("Removing soft preferences effects...")
    st.session_state.diffusion_kwargs['apply_guide']=False
    st.session_state.cost_function=None

def apply_hard(hard_constraints):
    st.write("Applying hard constraints logic...")
    response = inpainting_manager.generate_code(hard_constraints)
    code_str = inpainting_manager.extract_info(response)

    # Store for later display
    st.session_state.hard_code_str = code_str  

    st.session_state.code_str = code_str



def disable_hard():
    st.write("Disabling hard constraint logic...")
    st.session_state.code_str=None

# ------------------------
# Load model once
# ------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = "ckpt/32_final"
CKPT_PATH = CKPT_DIR + "/32_final.pth"

model_32 = load_model(CKPT_DIR, CKPT_PATH, device=DEVICE)
SAMPLE_SIZE = 512  # number of samples to generate for the given

CKPT_DIR = "ckpt/16_final"
CKPT_PATH = CKPT_DIR + "/16_final.pth"

model_16=load_model(CKPT_DIR,CKPT_PATH,device=DEVICE)

metrics = PackingMetrics()

llm_config = LLMConfig()
inpainting_manager = LLMPrompt(config=llm_config, resp_type="projection")
guide = LLMPrompt(config=llm_config, resp_type="guidance")
cost_function = None



if 'cost_function' not in st.session_state:
    st.session_state.cost_function=None

if 'code_str' not in st.session_state:
    st.session_state.code_str = None    

if 'soft_code_str' not in st.session_state:
    st.session_state.soft_code_str = None

if 'hard_code_str' not in st.session_state:
    st.session_state.hard_code_str = None



st.title("📦 Diffusion-Pack")

OBJECTIVES=["Utility Rate", "Packing Density", "Number of Cuboids"]

objective = st.sidebar.selectbox(
    "Select the objective",
    OBJECTIVES
)

AVAILABLE_PROJECTION_METHODS = ["EMS","CP", "EP", "None"]
PROJECTION_METHOD = st.sidebar.selectbox(
    "Select Projection Operator:",
    AVAILABLE_PROJECTION_METHODS
)
# Vectorized EMS batches placement across samples (much faster on GPU); only
# relevant when PROJECTION_METHOD == "EMS".
USE_VECTORIZED_EMS = st.sidebar.checkbox(
    "Use vectorized EMS (faster on GPU)",
    value=True,
    disabled=(PROJECTION_METHOD != "EMS"),
)
project_operator = get_projection_operator(
    PROJECTION_METHOD,
    projection_all_corners=False,
    use_vectorized_ems=USE_VECTORIZED_EMS,
)

# ------------------------
# Sidebar: Add Cuboids
# ------------------------
st.sidebar.header("Add Cuboids")
cuboids = []

if "seed" not in st.session_state:
    st.session_state.seed = 42

seed= st.sidebar.number_input("Data generation seed", min_value=0, max_value=10000, value=st.session_state.seed, step=1)
st.session_state.seed = seed

num_cuboids = st.sidebar.number_input("Number of Cuboids", min_value=1, max_value=36, value=1)


if "cuboids" not in st.session_state:
    st.session_state.cuboids = [[0.3, 0.3, 0.3] for _ in range(num_cuboids)]

col1, col2 = st.sidebar.columns(2)

with col1: 
    if st.sidebar.button("Generate CSD"):
        st.session_state.cuboids = generate_CSD(num_cuboids,st.session_state.seed)
        st.sidebar.success("CSD cuboids generated!")

with col2:
    if st.sidebar.button("Generate RSD"):
        st.session_state.cuboids = generate_RSD(num_cuboids,st.session_state.seed)
        st.sidebar.success("RSD cuboids generated!")

# Sync cuboids with number of cuboids input
# (this ensures both lists always have the same length)
if len(st.session_state.cuboids) != num_cuboids:
    st.session_state.cuboids = st.session_state.cuboids[:num_cuboids] + \
        [[0.3, 0.3, 0.3] for _ in range(num_cuboids - len(st.session_state.cuboids))]

# Local cuboids always reflect session state
cuboids = st.session_state.cuboids

st.sidebar.write("Manual Adjustments")
# Cuboid configuration inputs
for i in range(num_cuboids):
    with st.sidebar.expander(f"C{i+1} {index_to_color[i]} "):
        key_base = f"{i}_{st.session_state.cuboids[i]}"
        lx = st.number_input(f"Length {i+1}", min_value=0.1, max_value=1.0,
                             value=float(cuboids[i][0]), step=0.1, key=f"lx_{key_base}")
        ly = st.number_input(f"Width {i+1}", min_value=0.1, max_value=1.0,
                             value=float(cuboids[i][1]), step=0.1, key=f"ly_{key_base}")
        lz = st.number_input(f"Height {i+1}", min_value=0.1, max_value=1.0,
                             value=float(cuboids[i][2]), step=0.1, key=f"lz_{key_base}")
        cuboids[i] = [lx, ly, lz]


st.session_state.cuboids = cuboids


# Convert to tensor
if cuboids:
    dimensions = torch.tensor([st.session_state.cuboids], dtype=torch.float32, device=DEVICE)

# ------------------------
# Preference Integration
# ------------------------

if st.button("Clear"):
    st.session_state.soft_code_str=None
    st.session_state.hard_code_str=None 
col1, col2 = st.columns(2)


    

if not OPENAI_AVAILABLE:
    st.info(
        "ℹ️ `OPENAI_API_KEY` is not set — soft/hard preference generation is "
        "disabled. Set the key to enable it; packing inference works without it."
    )

with col1:
    soft_pref = st.text_input("Soft Preferences", placeholder="Enter soft preferences here...",
                              disabled=not OPENAI_AVAILABLE)
    st.checkbox(
            "Apply Soft Preferences",
            key="apply_soft",
            on_change=handle_soft_toggle,
            args=(soft_pref,),
            disabled=not OPENAI_AVAILABLE,
    )

    if st.session_state.soft_code_str:
        st.markdown("**Generated Soft Preference Code:**")
        st.code(st.session_state.soft_code_str, language='python')

with col2:
    hard_pref = st.text_input("Hard Preferences", placeholder="Enter hard preferences here...",
                              disabled=not OPENAI_AVAILABLE)
    st.checkbox(
            "Apply Hard Preferences",
            key="apply_hard",
            on_change=handle_hard_toggle,
            args=(hard_pref,),
            disabled=not OPENAI_AVAILABLE,
    )

    if st.session_state.hard_code_str:
        st.markdown("**Generated Hard Preference Code:**")
        st.code(st.session_state.hard_code_str, language='python')

# ------------------------
# Run Inference
# ------------------------
st.divider()
if st.button("🚀 Execute Packing"):
    st.write("Running inference... please wait ⏳")

    # Sampler selection: DDPM (stochastic) when any preference is active —
    # soft preferences (guidance) or hard preferences (inpainting) — since the
    # stochastic trajectory leaves room for the guide/constraints to steer the
    # sample. With no preferences, use DDIM (deterministic, fewer-step-friendly).
    using_preferences = (
        st.session_state.diffusion_kwargs.get("apply_guide", False)
        or st.session_state.apply_inpainting
    )
    sampler_type = "ddpm" if using_preferences else "ddim"
    # DDIM converges well in fewer steps; DDPM needs the full stochastic trajectory.
    num_sampling_steps = 100 if sampler_type == "ddim" else 250
    st.write(f"Sampler: **{sampler_type.upper()}** "
             f"({'preferences active' if using_preferences else 'no preferences'}), "
             f"{num_sampling_steps} sampling steps")

    predictions_list, placed_mask = run_inference(
        dimensions=dimensions,
        model=model_16 if num_cuboids<=16 else model_32,
        guide=guide,
        project_operator=project_operator,
        cost_function=st.session_state.cost_function,
        hard_constraints=st.session_state.code_str, # hard_constraints is code_str
        inpainting_manager=inpainting_manager,
        sample_size=SAMPLE_SIZE,
        device=DEVICE,
        num_training_steps=500,
        num_sampling_steps=num_sampling_steps,
        num_steps_projection=1,
        apply_projection=True,
        project_downward=False,
        apply_inpainting=st.session_state.apply_inpainting,
        diffusion_kwargs=st.session_state.diffusion_kwargs,
        seed=42,
        sampler_type=sampler_type,
        debug=True,
    )

    final_predictions = predictions_list[-1][1]
    centroids = torch.tensor(final_predictions[:, :, 0, :], device=DEVICE)
    dims = torch.tensor(final_predictions[:, :, 1, :], device=DEVICE)

    centroids, placed_mask, support_area_metric = stabilize_packing(
    centroids, dims, placed_mask, metrics
    )

    UR_metric = metrics.calculate_UR(
    centroids, dims, placed_mask
    )

    packing_density_metric=metrics.calculate_packing_density(
        centroids,dims,placed_mask
    )

    num_cuboids_placed=metrics.calculate_items_placed(placed_mask)

    if objective=='PD':
        final_metric=packing_density_metric
    elif objective=='UR':
        final_metric=UR_metric
    else:
        final_metric=num_cuboids_placed

    if st.session_state.cost_function is not None:
        cost_metric = st.session_state.cost_function(centroids, dimensions, color_to_index)
        if len(cost_metric.shape)>1:
            final_metric = -torch.sum(cost_metric, dim=1)
        else:
            final_metric = -cost_metric
        # select the number of cuboids

        indices, stable_packing_found = select_best_configurations(
            support_area_metric,
            num_cuboids_placed,
            placed_mask=placed_mask,
            support_threshold=0.6,
            num_packings=SAMPLE_SIZE//2,
        )
        indices = torch.argsort(final_metric[indices], descending=True)
    else:
        # select the confgurations with maximum number of cuboids placed and stable
        indices, stable_packing_found = select_best_configurations(
            support_area_metric,
            final_metric,
            placed_mask=placed_mask,
            support_threshold=0.6,
            num_packings=32,
        )
    NO_VALID_INDEX = -100
    INDEX = indices[-1] if len(indices) > 0 else NO_VALID_INDEX

    
    fig = plot_cuboids_pretty_streamlit(
        centroids[INDEX][placed_mask[INDEX]],
        dims[INDEX][placed_mask[INDEX]],
        colors=COLORS_CUBOIDS,
        show_container=True,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.write("inference completed")
