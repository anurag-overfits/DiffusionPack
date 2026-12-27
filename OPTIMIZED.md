# DiffusionPackOptimized

Working copy of `../DiffusionPack` for optimizing the projection step (P_C). The original folder is
the untouched baseline. Plan: `~/.claude/plans/ok-this-has-to-toasty-mango.md`.

## Step 1 (done): parity harness, benchmark, visualization
- `tests/parity.py`, `tests/test_ems_parity.py`: exact (`torch.equal`) parity vs `ProjectionsThroughEMS`
  on tie-heavy grid dims, RSD-like, continuous and over-full instances. The CUDA test auto-enables once
  `ProjectionsThroughEMSCuda` exists.
- `src/BPP_experiments/inference/ems_trace.py`: readable step-by-step oracle (equal to the reference).
- `scripts/bench_projection.py`: instances x candidates benchmark.
- `scripts/visualize_projection.py`: interactive HTML player + paper figure (PDF/SVG/PNG) in `docs/viz/`.

## Run
    pip install torch==2.5.1 numpy matplotlib plotly line_profiler pytest
    PYTHONPATH=src pytest tests/test_ems_parity.py tests/test_projection_trace.py
    python scripts/bench_projection.py
    python scripts/visualize_projection.py --source rsd --n 16 --seed 3 [--theme dark] [--offline]
    python scripts/visualize_projection.py --npz real_output.npz      # real model output
