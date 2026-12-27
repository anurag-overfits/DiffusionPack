# Post-diffusion stage timings and stabilization parity — Tesla T4

Same environment as `projection_t4.md` (g4dn.xlarge, T4, driver 610.57.04, CUDA 12.6, torch 2.5.1+cu124).
Run A: 2026-12-25 (projection kernel on, torch stabilization). Run B: 2026-12-27 (both kernels on).

**Command:** `python scripts/profile_pipeline.py` (defaults: candidates 16 32 512, N 16 32; median of 5 after
warm-up). One RSD instance with B candidates; uniform random centroids stand in for the diffusion output.
The 250-step denoiser is **not** included (no trained weights available). `finalize` = stabilization + `is_feasible`
+ UR/PD/count; `select` = best-of-B selection. All times in ms.

## Run A — projection kernel only (stabilization still torch)
| N | B | proj (vectorized) | proj (kernel) | finalize | select | total, kernel | total, vectorized |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 16 | 65.6 | 0.5 | 36.4 | 0.2 | 37.1 | 102.2 |
| 16 | 32 | 69.7 | 0.6 | 36.3 | 0.2 | 37.1 | 106.3 |
| 16 | 512 | 296.6 | 0.8 | 48.3 | 0.2 | 49.3 | 345.1 |
| 32 | 16 | 139.4 | 2.1 | 89.7 | 0.2 | 92.0 | 229.3 |
| 32 | 32 | 160.3 | 1.9 | 91.6 | 0.2 | 93.7 | 252.1 |
| 32 | 512 | 1237.0 | 5.4 | 91.5 | 0.2 | 97.1 | 1328.7 |

`finalize` was flat in B (launch-bound: the support metric loops over N in Python).

## Run B — projection and stabilization kernels
"total, vectorized" = vectorized projection + the new stabilization kernel (so it is not the original pipeline).
| N | B | proj (vectorized) | proj (kernel) | finalize | select | total, kernel | total, vectorized |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 16 | 65.9 | 0.5 | 1.2 | 0.2 | 2.0 | 67.3 |
| 16 | 32 | 70.4 | 0.6 | 1.2 | 0.2 | 2.0 | 71.8 |
| 16 | 512 | 297.6 | 0.8 | 1.2 | 0.2 | 2.3 | 299.1 |
| 32 | 16 | 139.3 | 1.9 | 1.2 | 0.2 | 3.3 | 140.7 |
| 32 | 32 | 160.0 | 1.9 | 1.2 | 0.2 | 3.3 | 161.5 |
| 32 | 512 | 1249.2 | 5.4 | 1.2 | 0.2 | 6.8 | 1250.7 |

Original pipeline (vectorized projection + torch stabilization) vs both kernels, from the "total, vectorized" column of
run A and "total, kernel" of run B: N=16,B=16: 102.2 -> 2.0 ms; N=32,B=16: 229.3 -> 3.3 ms; N=32,B=512: 1328.7 -> 6.8 ms.

## Parity (CUDA stabilization vs torch `pipeline.stabilize`, `torch.equal` on centroids / placed / support)
- `tests/test_stabilize_parity.py`: 65 stabilization + projection parity tests pass.
- Sweep of 360 batches (grid / rsd / continuous / overfull x N in 8, 16, 32, 48, 64 x batch size in 1, 3, 16, 32, 100, 512
  x projected / random-mask / all-placed inputs): **0 mismatching batches**.
- A plain left-to-right sum of the support areas differed by 1 ulp in one of 128 rows (three supporting boxes);
  the kernel reproduces torch's CUDA `sum(dim=1)` order instead. The target is the torch *CUDA* result.
