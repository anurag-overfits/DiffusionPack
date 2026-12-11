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
