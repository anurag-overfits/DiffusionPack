<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.svg">
    <img src="docs/assets/logo_light.svg" alt="" height="56" align="absmiddle">
  </picture>
  &nbsp;DiffusionPack
</h1>

### Offline Bin Packing with Custom Human Preferences

**IEEE Robotics and Automation Letters (RA-L)**

Anurag Maurya<sup>1</sup> · Shivam Vats<sup>2</sup> · Gautham Balachandran<sup>3</sup> · Ravi Prakash<sup>4</sup>

<sup>1</sup>Manav Robotics · <sup>2</sup>Brown University · <sup>3</sup>BITS Pilani · <sup>4</sup>Indian Institute of Science

[![Website](https://img.shields.io/badge/Website-diff--pack.github.io-2ea44f?style=for-the-badge&logo=googlechrome&logoColor=white)](https://diff-pack.github.io/)
[![Paper](https://img.shields.io/badge/IEEE%20RA--L-Paper-00629b?style=for-the-badge&logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/abstract/document/11789731)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/anurag-overfits/DiffusionPack)

![Python](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c?logo=pytorch&logoColor=white)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FLRA.2026.3752337-blue)](https://doi.org/10.1109/LRA.2026.3752337)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

The three-dimensional bin packing problem (3D-BPP) is fundamental in robotic palletizing and warehouse automation, where systems must generate compact, feasible layouts that also satisfy user-defined requirements. **DiffusionPack** formulates 3D-BPP as a conditional generation problem: a diffusion model learns the joint distribution of complete packing layouts, and a keypoint-based projection makes its samples physically feasible. User preferences are applied at inference time, without retraining. Hard constraints are enforced through inpainting, soft preferences through guidance functions, and natural-language instructions are translated into constraint code by an LLM.

Videos, an interactive demo and the results are on the **[project website](https://diff-pack.github.io/)**.

## Highlights

- **Hybrid diffusion–projection planner.** A DiT denoiser predicts all cuboid centroids jointly; a projection operator built on corner points (CP), extreme points (EP) or empty maximal spaces (EMS) turns the sample into a feasible, stable packing.
- **Preferences at inference time.** Hard preferences by inpainting, soft preferences by differentiable guidance. No retraining for a new preference.
- **Constraint-aware projection.** A projection operator that keeps inpainted cuboids where the preference put them and packs the remaining cuboids around them.
- **Natural-language conditioning.** GPT-4o translates an instruction into an inpainting rule or a cost function.
- **Train from scratch.** Dataset generators, training code and configs are included. This repository ships code only: no pretrained weights, datasets or result files.

## Contents

- [Installation](#installation)
- [Data](#data)
- [Training](#training)
- [Inference](#inference)
- [Custom Preferences](#custom-preferences)
- [Experiments](#experiments)
- [GUI](#gui)
- [Tests](#tests)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [Contact](#contact)
- [License](#license)

---

## Installation

Requires Linux, [Conda](https://docs.conda.io/en/latest/miniconda.html) and, for training, a CUDA GPU.

```bash
git clone https://github.com/anurag-overfits/DiffusionPack.git
cd DiffusionPack
chmod +x setup.sh
./setup.sh                 # creates the conda env "BPPs", installs PyTorch and the package
conda activate BPPs
python -c "import BPP_experiments"
```

`setup.sh` installs CUDA-enabled PyTorch 2.5.1, a prebuilt `flash-attn` wheel and the package in editable mode. `flash-attn` is optional: without it, or on CPU, the denoiser falls back to `torch.nn.functional.scaled_dot_product_attention`.

## Data

Datasets are generated, not downloaded.

```bash
python data/dataset_generator_optimal.py   # cut-and-pack instances with a known full packing (CSD)
python data/dataset_generator_RSD.py       # randomly sampled cuboids (RSD)
python data/visualize_dataset.py FILE       # inspect a generated file
```

The generator arguments (number of items, minimum dimension, seed, output path) are set in each script's `main`. Evaluation scripts expect the benchmark files in `benchmarks/`.

## Training

```bash
python scripts/use_trainer.py --train /path/to/train.pickle --val /path/to/val.pickle --out-dir ckpt
```

`--resume` continues from a checkpoint and `--no-wandb` disables logging. Batch size, epochs, learning rate and model size are set at the top of the script.

The configs used for the paper's models are in `checkpoints/`. The inference and experiment scripts look for trained checkpoints in `ckpt/`: `ckpt/16_final/` (up to 16 items) and `ckpt/32_final/` (17–32 items), each holding `<name>.pth` and its `config.yaml`.

## Inference

```bash
python scripts/inference.py --ckpt ckpt/32_final/32_final.pth --data /path/to/benchmark.pickle
```

The sampler, projection and guidance parameters are in `diffusion_kwargs`. The same pipeline is available as composable stages in `BPP_experiments.inference.pipeline`:

```python
import torch
from BPP_experiments.inference import pipeline as P

cfg = P.SamplerConfig()                                  # 512 candidates, 250 DDPM steps
x0 = P.sample_centroids(model, dims, cfg, "cuda", seed=0)     # dims: (N, 3) cuboid sizes in a unit container
B = cfg.sample_size
d = dims[None].repeat(B, 1, 1).to("cuda")
centroids, placed = P.project(x0, d, "EMS")              # or "CP", "EP"
fin = P.finalize(centroids, d, placed)                   # stabilize, support filter, metrics
best = P.select_best(fin, fin.stable)
```

## Custom Preferences

A preference is a list of atomic rules. From it the library derives the inpainting rule (hard), the cost function (soft) and a pass/fail predicate:

```python
from BPP_experiments.preferences.rules import RuleSpec

spec = RuleSpec([{"type": "corner", "a": 0, "sx": "left", "sy": "back"},
                 {"type": "on_top", "a": 2, "b": 1}])

x0 = P.sample_centroids(model, dims, cfg, "cuda", seed=0, inpaint_fn=spec.build())   # hard
x0 = P.sample_centroids(model, dims, cfg, "cuda", seed=0, cost_fn=spec.cost())       # soft
```

Rule types: `ground`, `wall`, `corner`, `pose`, `region`, `height_cap`, `k_on_floor`, `on_top`, `beside`, `same_level`, `clear`. Conventions: unit container, x left→right, y front→back, z up.

- **Constraint-aware projection** (`BPP_experiments.inference.ca_projection.ca_project`) treats the inpainting rule as a black box, places constrained cuboids first at their pinned positions and packs the rest around them.
- **Natural language** (`BPP_experiments.preferences.llm`): `generate_code(command, kind, cache_dir)` asks GPT-4o for an inpainting rule (`kind="hard"`) or a cost function (`kind="soft"`). It needs `OPENAI_API_KEY`; responses are cached on disk. The prompts are in `src/BPP_experiments/prompts.py`.

## Experiments

The runners in `experiments/` cover the projection-only controls, the projection variants, the constraint-aware projection and the preference suite (manual and LLM rules). They need trained checkpoints in `ckpt/` and benchmark files in `benchmarks/`.

```bash
experiments/run_all.sh gpu          # everything; resumable
python experiments/make_tables.py   # aggregate results/*.jsonl into results/RESULTS.md
```

| Experiment | Command |
|---|---|
| Controls and Diffusion-Only / CP / EP / EMS | `python experiments/run_unconstrained.py --n-per-file 40` |
| Projection timing | `python experiments/run_unconstrained.py --timing 2 5 10 250 --n-per-file 10` |
| Preferences, manual rules (hard and soft) | `python experiments/run_preferences.py --source manual` |
| LLM program generation | `python experiments/run_llm_codegen.py --n-objects 5 16 32 --per-family 6` |
| Preferences, LLM rules | `python experiments/run_preferences.py --source llm --per-family 6` |

Every runner appends one JSON line per finished instance to `results/`, skips what is already there and accepts `--shard i/n`. Sampling is seeded per instance. `results/` is not tracked by git.

## GUI

```bash
python scripts/app.py
```

Visualizes packings, runs inference interactively and loads datasets and checkpoints.

## GPU-accelerated projection and stabilization

The two stages that make a diffusion sample physically feasible, the projection P_C and the stabilization, now run
as CUDA kernels. They are **bit-exact** with the Python reference (`torch.equal` on centroids and masks), not an
approximation. Without a CUDA device or toolchain the original algorithms run (the constraint-aware path also batches
its rule calls on the CPU; its results are unchanged).
Everything below was measured on one Tesla T4 (AWS `g4dn.xlarge`, 4 vCPU, CUDA 12.6, torch 2.5.1); the per-run
tables are in [`docs/metrics/`](docs/metrics) and the development log is in [`OPTIMIZED.md`](OPTIMIZED.md).

| Stage | What was slow | What changed | Measured (T4) |
|---|---|---|---|
| **Projection P_C** (`pipeline.project`, EMS) | A greedy loop of N sequential steps. The reference runs per row on the CPU; the existing GPU path launches dozens of tiny kernels and syncs the host every step, so it cannot fill the GPU at 16-32 candidates. | One CUDA block per candidate row runs the whole loop on the device (free spaces and boxes in shared memory, no host sync). Ties and float arithmetic follow the reference exactly (`--fmad=false`, same list order, same `norm`). Many instances and rules go in one launch. | N=32, 16 rows: CPU reference 714 ms, existing GPU path 152 ms, kernel **2.7 ms**. N=32, 512 rows: 23.2 s / 1016 ms / **6.5 ms**. N=16, 16 rows: 238 / 68 / **0.7 ms**. |
| **Stabilization** (`pipeline.stabilize`, `finalize`) | Support metric looped over N in Python: 36-92 ms regardless of batch size (launch-bound). | One block per row; reproduces torch's CUDA `sum` order so the support values are identical. Also handles the immovable mask and discard flag of the constraint-aware variant. | `finalize` 36 ms to **1.2 ms** (N=16), 92 ms to **1.2 ms** (N=32); with immovable boxes 29-73x. |
| **Both together** (everything after the last denoising step) | | | N=32, 16 rows: 229 ms to **3.3 ms**. N=16: 102 ms to **2.0 ms**. N=32, 512 rows: 1329 ms to **6.8 ms**. |
| **Constraint-aware projection CA-P_C** (hard preferences) | Runs on the CPU, one candidate at a time; every candidate runs the greedy loop and calls the LLM-written rule many times. | Hybrid: the constrained phase (calls the rule, which is arbitrary Python) stays on the CPU, the free phase (the plain greedy loop) is a float64 CUDA kernel. The rule calls of all candidates are batched into one call, and the second application of an idempotent rule is skipped (both checked by probing the rule, falling back to the old path if the check fails). | Typed rules, N=16-32, 16-32 candidates: ground **16-87x**, mixed 3-15x, k-on-floor 2-4x. 12 rule programs written by Claude from `PROJECT_PROMPT`: **3-84x** (rule-call batching alone: 1.0-3.8x). |

Also fixed: `ProjectionsThroughEMSVectorized` (the old GPU path) differed from the reference on about 1 in 512 rows
(its free-space dedup was not exact). It is now exact (`dedup=False` by default) and a little faster. Numbers produced
with it before this change could differ from the reference on 0.2-0.6% of rows.

**How it is wired.** `pipeline.project` and `pipeline.stabilize` use the kernels automatically for float32 CUDA tensors
with N <= 64; `ca_project` uses the hybrid path on CUDA tensors. They are JIT-built on first use (`nvcc` and `ninja`
needed). Switches: `BPP_EMS_CUDA=0`, `BPP_STAB_CUDA=0`, `BPP_CA_CUDA=0`, `BPP_CA_BATCH=0`, `BPP_CA_IDEMPOTENT=0`.
Rows that overflow the kernel's limits (more than 256 free spaces) are redone with the vectorized op.

**Correctness checks.** `tests/test_ems_parity.py`, `test_stabilize_parity.py`, `test_ca_hybrid_parity.py`,
`test_ca_batching.py` compare each kernel with the reference on grid-aligned (forced ties), random, continuous and
overfull layouts and skip without a GPU. Randomized sweeps: 30,000 projection rows, 360 stabilization batches and 192
constraint-aware cases, all with 0 mismatches. Reproduce the timings with `scripts/bench_projection.py`,
`scripts/profile_pipeline.py`, `scripts/bench_ca_projection.py` and `scripts/profile_llm_rules.py`;
`scripts/visualize_projection.py` draws the step-by-step packing (`docs/viz/`).

### What is still slow

- **The denoiser.** The 250-step DiT sampling is about 5 s of the 6.2 s per instance in the paper's Table I, so these
  stages were at most about 1.2 s of it. Even at zero cost they cap the end-to-end gain near 1.2x. The denoiser is
  untouched and **was not timed here: there are no trained weights in this repo**, so no end-to-end number is
  claimed and `experiments/run_unconstrained.py` was not rerun with the kernels.
- **The constrained phase of CA-P_C is on the CPU.** It calls the user's rule as Python and does its own NumPy
  geometry. After batching the rule calls, what remains is that geometry: for rules that pin several mutually dependent
  boxes (k-on-floor, clearance) at N=32 it is 0.3-0.8 s for 16 candidates, and batching gained only 1.2-1.3x there.
  Moving that geometry into a kernel is the next step.
- **Hard preferences with unusual rules.** The rule is probed, not proven, to be batchable and idempotent; a rule that
  fails the probe takes the slower path.
- **Kernel limits.** N <= 64 cuboids and 256 free spaces per row (larger inputs fall back), float32 for the plain
  kernels (the constraint-aware free phase is float64).
- **One GPU and one host.** All numbers are a T4 with 4 vCPUs; CPU baselines would be faster on a bigger host,
  so the ratios against the CPU reference are smaller there. The rule programs are written by Claude, not GPT-4o, so
  they approximate, and do not measure, what GPT-4o generates.

## Tests

```bash
python -m pytest
```

Tests that need `ckpt/` or `benchmarks/` are skipped when those are absent. If ROS is on your `PYTHONPATH`, run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=`.

## Project Structure

```text
./
├── checkpoints/             training configs (no weights)
├── data/                    dataset generators and visualization
├── experiments/             experiment runners, run_all.sh, make_tables.py
├── scripts/                 training, inference, GUI
├── tests/                   test suite
└── src/BPP_experiments/
    ├── models/              DiT denoiser
    ├── inference/           sampling pipeline, projections, constraint-aware projection, metrics
    ├── preferences/         rule library, preference suite, LLM code generation
    ├── prompts.py           LLM prompts
    └── trainer.py           training loop
```

## Citation

If you find DiffusionPack useful in your research, please cite:

```bibtex
@article{maurya2026diffusionpack,
  title   = {DiffusionPack: Offline Bin Packing With Custom Human Preferences},
  author  = {Maurya, Anurag and Vats, Shivam and Balachandran, Gautham and Prakash, Ravi},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2027},
  volume  = {12},
  number  = {1},
  pages   = {726--733},
  doi     = {10.1109/LRA.2026.3752337}
}
```

## Contact

For questions about DiffusionPack, contact **Anurag Maurya** at [anurag.maurya.temp@gmail.com](mailto:anurag.maurya.temp@gmail.com), or open a [GitHub issue](https://github.com/anurag-overfits/DiffusionPack/issues).

## License

The DiffusionPack code is released under the [MIT License](LICENSE).

<div align="center">
<sub>Project page: <a href="https://diff-pack.github.io/">diff-pack.github.io</a> · Paper: <a href="https://doi.org/10.1109/LRA.2026.3752337">doi:10.1109/LRA.2026.3752337</a> · Contact: <a href="mailto:anurag.maurya.temp@gmail.com">anurag.maurya.temp@gmail.com</a></sub>
</div>
