# Constraint-aware stabilization (immovable mask + discard) — Tesla T4

Recorded 2026-12-27. Same environment as `projection_t4.md` (g4dn.xlarge, T4, driver 610.57.04, CUDA 12.6, torch 2.5.1+cu124).

**Command:** `python scripts/profile_pipeline.py --immovable --candidates 16 32 512 --n 16 32`
(RSD instance, projected candidates, random immovable mask on ~20% of the placed cuboids; median of 5 after warm-up).
`finalize` = constraint-aware stabilization + feasibility + UR/PD/count. Torch path = `BPP_STAB_CUDA=0`.

| N | B | finalize, torch | finalize, kernel | speedup |
|--:|--:|--:|--:|--:|
| 16 | 16 | 35.7 ms | 1.3 ms | 29x |
| 16 | 32 | 35.8 ms | 1.2 ms | 29x |
| 16 | 512 | 36.7 ms | 1.3 ms | 29x |
| 32 | 16 | 91.8 ms | 1.3 ms | 72x |
| 32 | 32 | 91.7 ms | 1.3 ms | 73x |
| 32 | 512 | 92.8 ms | 1.3 ms | 73x |

## Parity (kernel vs torch `pipeline.stabilize(..., immovable=...)`, `torch.equal` on centroids / placed / support / discard)
- `tests/test_stabilize_parity.py`: random immovable masks (10% / 40% / 100% of cuboids, including unplaced ones) over
  projected and random inputs, grid / rsd / overfull, N in 8, 16, 32; plus real immovable masks from `ca_project`
  for four rule sets (ground, on_top, mixed, k_on_floor). All 116 tests in `test_stabilize_parity.py` +
  `test_ca_projection.py` pass; the full suite passes (11 skipped, as before).
- Sweep of 360 batches (4 kinds x N in 8..64 x batch size 1..512 x immovable fraction 5% / 30% / 70%):
  **0 mismatching batches** (32,377 rows flagged `discard` across the sweep, so that branch is exercised).
