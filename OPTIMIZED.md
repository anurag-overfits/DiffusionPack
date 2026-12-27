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

## Step 2 (done): CUDA kernel for plain P_C
- `src/BPP_experiments/inference/cuda/ems_project.cu` (+ `ems_binding.cpp`), class
  `ProjectionsThroughEMSCuda` in `projections.py`, dispatched from `pipeline.project()` for float32 CUDA
  input (disable with `BPP_EMS_CUDA=0`). One block per row; whole placement loop on device.
- Bit-exact vs `ProjectionsThroughEMS`: 0 mismatches in 30k random rows (grid/rsd/continuous/overfull).
  Distance uses explicit `fmaf` in torch's accumulation order (verified on x86); everything else
  `--fmad=false`.
- T4, N=32, 16 candidates: 2.1 ms vs 139 ms (old vectorized GPU) vs 714 ms (CPU reference).
- `scripts/profile_pipeline.py`: post-diffusion stage timing. After the kernel, `finalize`
  (stabilization + metrics) dominates (~36 ms at N=16, ~90 ms at N=32, flat in B => launch-bound).

## Step 3 (done): CUDA stabilization
- `cuda/ems_stabilize.cu`, `stabilize_cuda` in `projections.py`; `pipeline.stabilize` dispatches to it when no
  `immovable` mask is given (disable with `BPP_STAB_CUDA=0`; falls back to torch for `max_iters > 5`, N > 64, non-fp32).
- Equal to the torch implementation (`torch.equal` on centroids, placed, support): 360 batches over
  grid/rsd/continuous/overfull x N in 8..64 x batch sizes 1..512, 0 mismatches. Two details were needed:
  * the torch loop stops only when NO row in the batch is unstable, so already-stable rows still get extra
    drop passes -> the kernel records every round per row and the stop round is chosen on-device;
  * `area.sum(dim=1)` on CUDA has a size-dependent summation order (block width from N and batch size); it is
    reproduced exactly (`torch_cuda_sum`) -- plain left-to-right sums differ by 1 ulp (seen once in 128 rows).
  The target is the torch *CUDA* result; torch on CPU sums in yet another order.
- Constraint-aware variant (`immovable` mask + `discard` flag) is handled by the same kernel: immovable cuboids are
  never dropped or removed and are excluded from the "unstable" set; `discard` is derived from the support of the
  chosen round. Used by `finalize(..., immovable=...)` on the CA-P_C path (`ca_project` output).
  Timings / parity: `docs/metrics/stabilization_immovable_t4.md`.
- T4: `finalize` 36 ms -> 1.2 ms (N=16), 90 ms -> 1.2 ms (N=32). Post-diffusion total (projection + stabilization +
  metrics + selection), B=16, N=32: ~229 ms -> 3.3 ms.

## Step 4 (done): hybrid constraint-aware projection (CA-P_C)
- `ca_project_single(..., stop_before_free=True)` runs only the constrained phase (the part that calls the rule `f`,
  so it stays on the CPU, optionally in the process pool) and returns the state where the plain greedy loop would
  take over: placed boxes + free-space list in order (`CAResult.pending/ems_min/ems_max`). Once every constrained
  cuboid is placed the loop can only run `best_free`, so the split point is exact.
- `cuda/ca_free.cu` (`ca_free_cuda`): float64 kernel for that remaining free phase, one block per candidate, same
  arithmetic as the numpy code (box re-derived from the centre, `sqrt((x*x+y*y)+z*z)` without fma, strict-`<` ties
  = lowest flat index). `ca_project` uses it for CUDA inputs (`BPP_CA_CUDA=0` disables); candidates whose free-space
  list exceeds 256 or overflows are redone on the CPU. `satisfied` is checked with one batched call of `f`.
- Equal to the pure-CPU `ca_project`: `tests/test_ca_hybrid_parity.py` (`torch.equal` on centroids, placed,
  satisfied, immovable) + a randomized sweep.
- Timings and the sweep result: `docs/metrics/ca_projection_t4.md`.

## Step 5 (done): profile the constrained phase with generated-style rules
- `scripts/profile_llm_rules.py`: per program, how many candidates reach the free phase, rule calls and cost per
  call, the share of the CPU constrained phase spent inside the rule, and CA-P_C before (CPU only) / after (hybrid).
  The programs are **hand-written stand-ins** in the style of the GPT-4o prompt (vectorized torch, `index_dict`
  lookups, clamps), from minimal to loop-heavy - not real model output (none is cached; the API needs a key).
  Real programs can be profiled with `--codes-dir`.
- Results and what they mean: `docs/metrics/ca_generated_rules_t4.md`.
- Programs written by **Claude** (not GPT-4o: no API key was available and none is cached) from the repo's
  `PROJECT_PROMPT`, one per natural-language command, are in `scripts/claude_rules/` (12 commands covering ground, wall,
  corner, on-top, side-by-side, half-bin, same level, k-on-floor, height cap, clearance, a stack of three, a mixed
  command). Run: `python scripts/profile_llm_rules.py --codes-dir scripts/claude_rules`. Results:
  `docs/metrics/ca_claude_rules_t4.md`. They are a realistic proxy, not a measurement of GPT-4o's output.

## Step 6 (done): batch the rule calls across candidates, skip the second application for idempotent rules
- `ca_projection.ca_project_many`: the constrained phase of each candidate is a generator (`_ca_steps`) that yields its
  rule requests; the driver evaluates all pending requests of all candidates with ONE call of `f`. Guarded by
  `analyze_rule` probes (`batchable`, `idempotent`); `BPP_CA_BATCH=0` / `BPP_CA_IDEMPOTENT=0` restore the old behaviour.
- Equal to the old path exactly: `tests/test_ca_batching.py`. Timings and what is left:
  `docs/metrics/ca_batched_rules_t4.md` (batching gain 1.0-3.8x; CA-P_C 3.0-83.9x vs CPU-only).

## TODO
- [x] **`ProjectionsThroughEMSVectorized` vs reference divergence: fixed.** Cause: its EMS dedup (`torch.unique`),
      two ways. (1) The dedup key was rounded to 1e-6, so it merged free spaces that are close but not equal
      (N=16 row 146, N=32 rows 271 and 482). (2) The reference never dedups and splits only the chosen EMS, so an
      exact twin of the chosen EMS stays whole there; dropping it removes candidates from the next step on
      (N=32 row 176, step 15). Fix: dedup is now opt-in (`dedup=False` by default); dead-slot compaction stays and
      is exact. Now 0/512 rows differ at N=16 and N=32 on CPU and on the T4, and it is slightly faster
      (B=16: 59 vs 65 ms at N=16, 136 vs 142 ms at N=32). Regression tests: `tests/test_projection.py`.
      Impact: any number produced with the vectorized op before this fix (`max_ems=None`, i.e. the old default
      `pipeline.project` EMS path on GPU) could differ from the reference on about 0.2-0.6% of rows.
- [ ] Hard-preference CA-P_C, remaining: rule calls are batched now (step 6); the constrained phase's own NumPy geometry is
      the CPU floor (k-on-floor / clearance at N=32: `best_free` via the deferral step, `_overlaps`). Options: move that
      geometry to a kernel or batch it across candidates too. Re-profile with real GPT-4o programs when cached responses
      or an API key are available (Claude-written ones are done).
- [ ] Shared-source C++/OpenMP CPU path for plain P_C (fallback / parity oracle).
- [ ] End-to-end timing with real DiT weights (none in `checkpoints/`), and rerun `experiments/run_unconstrained.py`.
