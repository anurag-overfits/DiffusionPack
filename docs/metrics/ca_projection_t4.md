# Hybrid constraint-aware projection (CA-P_C) — Tesla T4

Recorded 2026-12-27. Same environment as `projection_t4.md` (g4dn.xlarge: T4, **4 vCPU**, driver 610.57.04, CUDA 12.6,
torch 2.5.1+cu124).

**Command:** `python scripts/bench_ca_projection.py` (defaults: rules ground / mixed / k_on_floor, N in 16, 32,
B in 16, 32 candidates of one instance, 1 and 4 CPU workers; median of 3 after warm-up; spawn-based process pool).
The rules are the typed rules from `tests/test_ca_projection.py`; candidates are inpainted with the rule first.

- **before**: `BPP_CA_CUDA=0 BPP_STAB_CUDA=0` — constrained *and* free phase on the CPU, torch stabilization.
- **after**: constrained phase on the CPU (same pool), free phase and stabilization as CUDA kernels.
- `ca` = `ca_project(..., require_support=True)` including `analyze_rule` (probing the rule), `fin` =
  `finalize(..., immovable=imm)` (constraint-aware stabilization + metrics). `wk` = CPU workers. Times in ms.
- Outputs (centroids, placed, satisfied, immovable, finalized centroids) were identical before and after in every
  row (the script flags any difference; none was flagged).

| rule | N | B | wk | before ca | before fin | before total | after ca | after fin | after total | speedup |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ground | 16 | 16 | 1 | 725.3 | 58.5 | 783.8 | 15.2 | 1.4 | 16.6 | 47.3x |
| ground | 16 | 16 | 4 | 166.0 | 36.8 | 202.8 | 11.5 | 1.4 | 12.9 | 15.7x |
| ground | 16 | 32 | 1 | 652.7 | 36.6 | 689.3 | 26.1 | 1.3 | 27.5 | 25.1x |
| ground | 16 | 32 | 4 | 311.8 | 36.9 | 348.7 | 16.8 | 1.4 | 18.2 | 19.1x |
| ground | 32 | 16 | 1 | 2113.1 | 69.0 | 2182.1 | 35.4 | 1.4 | 36.8 | 59.3x |
| ground | 32 | 16 | 4 | 923.3 | 69.4 | 992.7 | 32.1 | 1.5 | 33.6 | 29.5x |
| ground | 32 | 32 | 1 | 4203.9 | 69.5 | 4273.4 | 47.7 | 1.4 | 49.1 | 87.0x |
| ground | 32 | 32 | 4 | 1825.8 | 69.7 | 1895.5 | 38.9 | 1.4 | 40.3 | 47.0x |
| mixed | 16 | 16 | 1 | 411.3 | 48.2 | 459.5 | 128.6 | 1.5 | 130.1 | 3.5x |
| mixed | 16 | 16 | 4 | 198.7 | 48.3 | 247.0 | 66.1 | 1.6 | 67.7 | 3.7x |
| mixed | 16 | 32 | 1 | 800.6 | 48.4 | 849.0 | 250.5 | 1.6 | 252.1 | 3.4x |
| mixed | 16 | 32 | 4 | 367.2 | 48.6 | 415.8 | 126.4 | 1.6 | 128.0 | 3.2x |
| mixed | 32 | 16 | 1 | 2095.7 | 69.8 | 2165.4 | 154.1 | 1.6 | 155.6 | 13.9x |
| mixed | 32 | 16 | 4 | 963.2 | 69.8 | 1033.0 | 93.2 | 1.6 | 94.8 | 10.9x |
| mixed | 32 | 32 | 1 | 4228.8 | 70.1 | 4298.8 | 281.6 | 1.6 | 283.2 | 15.2x |
| mixed | 32 | 32 | 4 | 1889.7 | 70.1 | 1959.8 | 155.5 | 1.6 | 157.1 | 12.5x |
| k_on_floor | 16 | 16 | 1 | 511.3 | 36.9 | 548.2 | 279.6 | 1.6 | 281.2 | 1.9x |
| k_on_floor | 16 | 16 | 4 | 231.6 | 37.0 | 268.6 | 126.1 | 1.6 | 127.7 | 2.1x |
| k_on_floor | 16 | 32 | 1 | 999.2 | 36.9 | 1036.1 | 514.2 | 1.6 | 515.8 | 2.0x |
| k_on_floor | 16 | 32 | 4 | 466.4 | 37.1 | 503.5 | 251.3 | 1.5 | 252.9 | 2.0x |
| k_on_floor | 32 | 16 | 1 | 2447.1 | 69.9 | 2516.9 | 656.6 | 1.6 | 658.2 | 3.8x |
| k_on_floor | 32 | 16 | 4 | 1076.4 | 70.4 | 1146.8 | 358.6 | 1.6 | 360.2 | 3.2x |
| k_on_floor | 32 | 32 | 1 | 4842.7 | 69.2 | 4912.0 | 1482.7 | 1.6 | 1484.3 | 3.3x |
| k_on_floor | 32 | 32 | 4 | 2155.2 | 70.1 | 2225.3 | 718.1 | 1.6 | 719.7 | 3.1x |

## Reading the table
- The free phase and the stabilization are gone from the CPU, so what remains in "after ca" is the constrained
  phase (rule calls + candidate enumeration for the pinned cuboids + `analyze_rule`). It grows with the number of
  constrained cuboids: "after ca" is 11-48 ms for ground (1 pinned), 66-282 ms for mixed (3) and 126-1483 ms for
  k_on_floor (4 pinned, sort-based), so the end-to-end speedup is 16-87x for ground, 3-15x for mixed and 2-4x for
  k_on_floor.
- The earlier single-thread estimate from a laptop (constrained phase ~0-10 ms/candidate) was too optimistic for
  this 4-vCPU box: here (1 worker) it is ~1-2 ms (ground), ~8-10 ms (mixed) and ~16-46 ms (k_on_floor) per candidate.

## Parity
- `tests/test_ca_hybrid_parity.py`: 60 tests (13 rule sets x N in 16, 32 x with/without `require_support`, several
  seeds, raw non-inpainted candidates, an unsatisfiable rule, empty rule) all pass with `torch.equal` against the
  CPU path.
- Randomized sweep: 192 cases (N in 16, 24, 32, 48; batch 1-64; random rule sets; support on/off) with **0
  mismatches**; 4,742 of 4,962 candidates went through the GPU free phase (136,762 free cuboids placed by the kernel).
