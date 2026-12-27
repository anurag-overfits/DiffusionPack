# Constraint-aware path with generated-style rules — Tesla T4 box (4 vCPU)

Recorded 2026-12-27. Environment as in `ca_projection_t4.md` (g4dn.xlarge, T4, driver 610.57.04, CUDA 12.6, torch 2.5.1+cu124).
The full test suite passes on this box (11 tests skipped, as before).

**Caveat — the programs are stand-ins.** There are no cached GPT-4o responses in the repo and no API key was used, so
`scripts/profile_llm_rules.py` runs hand-written programs in the style the prompt requires (vectorized torch,
`index_dict` lookups, clamps, no Python `if` on tensors; one with a Python loop over cuboids, one with a pairwise
loop as a worst-case style). They show how the cost splits, not how real model output behaves.

**Command:** `python scripts/profile_llm_rules.py` (N = 16, 32; 16 candidates of one instance, inpainted with the rule
first; 1 CPU worker; `require_support=True`). Times in ms. Columns: `cons` = constrained cuboids found by
`analyze_rule`; `->free` = share of candidates that get past the constrained phase (the others fail there: the loop stops, the
rest stays unplaced and `satisfied=False`; they never reach the GPU); `analyze` = rule probing, once per instance; `f calls` and `f ms/call` = rule evaluations per candidate and
cost of one; `phase1/cand` = constrained phase per candidate (CPU); `in rule` = share of that spent inside the rule;
`full CPU/cand` = the whole candidate on the CPU (before); `hybrid B total` = `ca_project` for the 16 candidates with the
GPU free phase (after); `CPU-only B total` = full CPU per candidate x 16 (before).

| program | N | cons | ->free | analyze | f calls | f ms/call | phase1/cand | in rule | full CPU/cand | hybrid B total | CPU-only B total | speedup |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ground | 16 | 1 | 100% | 7.4 | 4.0 | 0.046 | 0.75 | 24% | 19.98 | 16.1 | 319.7 | 19.9x |
| ground | 32 | 1 | 100% | 2.1 | 4.0 | 0.046 | 0.79 | 23% | 132.26 | 37.4 | 2116.1 | 56.6x |
| wall | 16 | 1 | 100% | 0.9 | 4.0 | 0.060 | 0.82 | 29% | 20.34 | 17.0 | 325.5 | 19.2x |
| wall | 32 | 1 | 100% | 1.5 | 4.0 | 0.060 | 0.84 | 28% | 135.69 | 36.4 | 2171.0 | 59.6x |
| on_top | 16 | 2 | 100% | 1.2 | 6.0 | 0.142 | 2.01 | 42% | 20.73 | 36.6 | 331.7 | 9.1x |
| on_top | 32 | 2 | 100% | 1.8 | 6.0 | 0.142 | 2.04 | 42% | 134.12 | 58.9 | 2146.0 | 36.4x |
| mixed | 16 | 3 | 100% | 1.5 | 19.8 | 0.196 | 6.85 | 56% | 24.36 | 112.6 | 389.7 | 3.5x |
| mixed | 32 | 3 | 94% | 2.1 | 19.4 | 0.195 | 6.75 | 56% | 133.52 | 137.8 | 2136.3 | 15.5x |
| k_on_floor | 16 | 4 | 94% | 1.5 | 42.5 | 0.183 | 15.19 | 51% | 32.35 | 246.9 | 517.7 | 2.1x |
| k_on_floor | 32 | 4 | 94% | 2.1 | 53.8 | 0.203 | 28.34 | 39% | 146.10 | 486.6 | 2337.6 | 4.8x |
| clear (verbose) | 16 | 2 | 100% | 1.2 | 6.0 | 0.125 | 1.86 | 40% | 20.69 | 34.5 | 331.0 | 9.6x |
| clear (verbose) | 32 | 2 | 100% | 1.8 | 6.0 | 0.126 | 1.91 | 40% | 134.60 | 56.1 | 2153.6 | 38.4x |
| loop over all cuboids | 16 | 2 | 100% | 1.1 | 8.0 | 0.114 | 3.63 | 25% | 25.05 | 63.5 | 400.9 | 6.3x |
| loop over all cuboids | 32 | 2 | 100% | 1.7 | 8.0 | 0.117 | 4.77 | 20% | 155.20 | 108.0 | 2483.2 | 23.0x |
| pairwise loop (worst-case style) | 16 | 1 | 100% | 8.4 | 4.0 | 1.783 | 7.79 | 92% | 31.02 | 141.4 | 496.3 | 3.5x |
| pairwise loop (worst-case style) | 32 | 1 | 100% | 17.0 | 4.0 | 3.576 | 15.11 | 95% | 152.66 | 292.2 | 2442.6 | 8.4x |

## What it shows
- **Speedup 2.1x-60x** for these programs. It is largest when few cuboids are pinned and N is large: the free phase,
  which moved to the GPU, is 53-99% of the old per-candidate time (phase1/cand vs full CPU/cand), e.g. 99% for
  `ground` at N=32 but 53% for the 4-cuboid sorted rule at N=16 (2.1x, the smallest speedup). The loop-heavy pairwise
  program gets 3.5x at N=16 because its rule calls dominate.
- **The rule is now the main remaining CPU cost.** In the constrained phase that stays on the CPU, 20-56% of the time is
  spent inside the rule for vectorized programs, and 92-95% for the pairwise-loop program (1.8-3.6 ms per call).
  A vectorized call is cheap (0.05-0.2 ms) but there are 4-54 calls per candidate, so the count matters more than the
  cost of a call.
- Rule analysis (`analyze_rule`) is 0.9-2.1 ms for vectorized programs (7.4 ms for the first, which includes warm-up)
  and 8-17 ms for the pairwise loop, once per instance.
- Candidates that fail in the constrained phase (6%, i.e. 1 of 16, for `mixed` at N=32 and `k_on_floor` at both N)
  never reach the GPU and are unchanged.

## Not measured
Real GPT-4o programs; more than one CPU worker for this script (see `ca_projection_t4.md` for 1 vs 4 workers with the
typed rules); how often hard preferences occur in the actual workload.

## Possible next steps (not done)
Batch the rule calls across candidates (lockstep over the pinned cuboids) to cut the call count; skip the second
application of `f` for rules that are idempotent. Both change the constrained phase and need their own parity tests.
