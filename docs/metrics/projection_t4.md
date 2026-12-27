# Projection (P_C) timings and parity — Tesla T4

Recorded 2026-12-25. Raw numbers copied from the runs; nothing re-derived.

**Environment:** AWS `g4dn.xlarge` (1x Tesla T4, 4 vCPU), driver 610.57.04, CUDA 12.6, torch 2.5.1+cu124,
Python 3.9. The CPU reference runs on that instance's 4 vCPUs, so CPU ratios would be smaller on a faster host.

**Command:** `python scripts/bench_projection.py --device cuda --instances 1 4 16 --candidates 16 32 --n 16 32 --repeat 5`
(kind `rsd`; median of 5 after warm-up; GPU rows include an explicit `cuda.synchronize()`).
`rows = instances x candidates`; each row is an independent candidate layout. Kernel time covers the projection only
(no stabilization, no denoiser, no host transfer).

| N | instances | candidates | rows | reference (CPU) | vectorized (GPU, existing) | CUDA kernel |
|--:|--:|--:|--:|--:|--:|--:|
| 16 | 1 | 16 | 16 | 238.0 ms | 68.3 ms | 0.7 ms |
| 16 | 1 | 32 | 32 | 481.4 ms | 71.3 ms | 0.6 ms |
| 16 | 4 | 16 | 64 | 982.5 ms | 75.7 ms | 0.6 ms |
| 16 | 4 | 32 | 128 | 1968.2 ms | 88.8 ms | 0.6 ms |
| 16 | 16 | 16 | 256 | 3924.0 ms | 94.1 ms | 0.6 ms |
| 16 | 16 | 32 | 512 | 7870.0 ms | 119.2 ms | 0.9 ms |
| 32 | 1 | 16 | 16 | 714.3 ms | 151.6 ms | 2.7 ms |
| 32 | 1 | 32 | 32 | 1426.2 ms | 162.3 ms | 2.1 ms |
| 32 | 4 | 16 | 64 | 3085.7 ms | 215.0 ms | 2.4 ms |
| 32 | 4 | 32 | 128 | 6152.9 ms | 326.3 ms | 2.5 ms |
| 32 | 16 | 16 | 256 | 12274.1 ms | 550.0 ms | 4.3 ms |
| 32 | 16 | 32 | 512 | 23217.5 ms | 1015.7 ms | 6.5 ms |

## Parity (CUDA kernel vs `ProjectionsThroughEMS`)
- `tests/test_ems_parity.py`: all CUDA cases pass (`torch.equal` on centroids and placed mask; grid / rsd /
  continuous / overfull x N in 5, 16, 32, plus independent-row and row-permutation checks).
- 30,000 random rows (4 kinds x N in 8, 16, 32): **0 mismatching rows**.

## Divergence of the existing vectorized op: found and fixed
On 512 candidates of one RSD instance, `ProjectionsThroughEMSVectorized(max_ems=None)` differed from the reference
in 1/512 rows (N=16) and 3/512 rows (N=32); the kernel matched the reference in all of them. Cause: its EMS dedup
(merged free spaces equal only after 1e-6 rounding; dropped exact twins of the chosen EMS that the reference keeps
whole). Dedup is now opt-in (`dedup=False`), after which the op matches the reference on all 512 rows at both sizes.
The "vectorized (GPU, existing)" column above was measured *before* the fix (dedup on); with it off the op is
slightly faster (B=16: 59 vs 65 ms at N=16, 136 vs 142 ms at N=32). See `OPTIMIZED.md`.
