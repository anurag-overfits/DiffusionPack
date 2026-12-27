# Constraint-aware path with batched rule calls — Tesla T4 box (4 vCPU)

Recorded 2026-12-28. Environment as in `ca_projection_t4.md` (g4dn.xlarge, T4, driver 610.57.04, CUDA 12.6, torch 2.5.1+cu124).
Programs: the 12 Claude-written ones in `scripts/claude_rules/` (not GPT-4o output; see `ca_claude_rules_t4.md`).

## What changed
1. **Rule calls batched across candidates** (`ca_project_many`). Each candidate's constrained phase is a generator that
   yields its rule requests; all pending requests are concatenated and evaluated with one call of `f`, then split back.
   16 candidates make about as many rule calls as one. It needs `f` to treat batch rows independently, which
   `analyze_rule` checks bit for bit on ragged splits of its probe layouts (`RuleAnalysis.batchable`); otherwise the
   old one-candidate-at-a-time path runs. Pool chunks are now one per worker (before: up to 32 chunks, i.e. one
   candidate each, which would defeat batching).
2. **Second application of `f` skipped for idempotent rules.** `f` was applied twice per request so chained rules
   reach their fixed point. `analyze_rule` now checks `f(f(x)) == f(x)` bit for bit on all probe layouts
   (`RuleAnalysis.idempotent`); if it holds, one application is used. This is a probe, not a proof: a rule that is
   non-idempotent only on layouts the probes never produce would be treated as idempotent.
   `BPP_CA_IDEMPOTENT=0` / `BPP_CA_BATCH=0` switch the two off.
3. **Equal to before:** `tests/test_ca_batching.py` (102 tests: 13 rule specs + 12 Claude programs, N=16/32, with and
   without `stop_before_free`) compares every field of every `CAResult` against the original path, exactly. All 25
   programs are classified idempotent and batchable, so both optimisations are active in those tests. Also a rule
   that needs two applications and a rule that couples batch rows are detected and handled. With the existing
   hybrid parity tests: 181 CA tests pass on the T4 box; full suite 235 passed, 11 skipped (before the batching work).

## Results
**Command:** `python scripts/profile_llm_rules.py --n 16 32 --candidates 16 --codes-dir scripts/claude_rules`
(16 candidates of one instance, 1 CPU worker, `require_support=True`, times in ms).
`CPU-only` = original path, unchanged (one candidate at a time, `f` twice). `hybrid` = GPU free phase with batching
and the idempotent skip (now the default). `no-batch hybrid` = the previous hybrid (what `ca_claude_rules_t4.md`
measured). `rule calls` = calls of `f` for all 16 candidates with batching (before: `f calls` per candidate x 16).
`phase1 B` = constrained phase for all 16 candidates with batching.

| program | N | cons | ->free | full CPU/cand | hybrid B total | CPU-only B total | speedup vs CPU-only | rule calls (16 cand) | phase1 B | no-batch hybrid | batching gain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 01 ground | 16 | 1 | 100% | 0.78 | 329.7 | 10.9 | 30.4x | 2 | 5.9 | 17.0 | 1.6x |
| 01 ground | 32 | 1 | 100% | 0.81 | 2125.4 | 32.2 | 66.0x | 2 | 6.2 | 32.7 | 1.0x |
| 02 left_wall | 16 | 1 | 100% | 0.72 | 324.4 | 9.4 | 34.4x | 2 | 4.9 | 15.7 | 1.7x |
| 02 left_wall | 32 | 1 | 100% | 0.75 | 2177.5 | 25.9 | 83.9x | 2 | 5.5 | 32.1 | 1.2x |
| 03 corner | 16 | 1 | 100% | 0.94 | 330.2 | 10.6 | 31.1x | 2 | 5.0 | 20.2 | 1.9x |
| 03 corner | 32 | 1 | 100% | 0.96 | 2158.7 | 32.3 | 66.9x | 2 | 5.5 | 41.6 | 1.3x |
| 04 on_top | 16 | 2 | 100% | 2.65 | 345.0 | 20.9 | 16.5x | 4 | 13.6 | 48.9 | 2.3x |
| 04 on_top | 32 | 2 | 100% | 2.74 | 2092.8 | 37.5 | 55.8x | 4 | 14.8 | 68.1 | 1.8x |
| 05 right_of | 16 | 2 | 100% | 3.12 | 346.5 | 21.4 | 16.2x | 4 | 13.1 | 57.8 | 2.7x |
| 05 right_of | 32 | 2 | 100% | 3.18 | 2102.0 | 43.0 | 48.9x | 4 | 14.2 | 78.8 | 1.8x |
| 06 left_half | 16 | 2 | 100% | 3.15 | 374.3 | 22.5 | 16.6x | 6 | 15.6 | 56.0 | 2.5x |
| 06 left_half | 32 | 2 | 100% | 3.16 | 2226.1 | 48.0 | 46.4x | 6 | 16.8 | 79.3 | 1.7x |
| 07 same_level | 16 | 2 | 100% | 2.42 | 331.7 | 20.5 | 16.2x | 6 | 14.6 | 43.7 | 2.1x |
| 07 same_level | 32 | 2 | 100% | 2.50 | 1952.6 | 44.0 | 44.4x | 6 | 15.9 | 64.1 | 1.5x |
| 08 k_on_floor | 16 | 4 | 100% | 12.60 | 475.7 | 70.2 | 6.8x | 20 | 57.1 | 209.2 | 3.0x |
| 08 k_on_floor | 32 | 4 | 75% | 64.34 | 2459.0 | 824.6 | 3.0x | 130 | 766.9 | 1055.5 | 1.3x |
| 09 height_cap | 16 | 1 | 100% | 1.00 | 328.5 | 11.5 | 28.6x | 2 | 5.3 | 22.0 | 1.9x |
| 09 height_cap | 32 | 1 | 100% | 1.02 | 2141.8 | 32.5 | 65.8x | 2 | 5.6 | 42.6 | 1.3x |
| 10 clear_of | 16 | 2 | 81% | 9.55 | 446.0 | 97.0 | 4.6x | 30 | 89.6 | 159.0 | 1.6x |
| 10 clear_of | 32 | 2 | 88% | 24.67 | 2339.3 | 366.4 | 6.4x | 62 | 330.6 | 430.7 | 1.2x |
| 11 stack_of_three | 16 | 3 | 100% | 6.37 | 395.6 | 36.2 | 10.9x | 7 | 26.8 | 111.0 | 3.1x |
| 11 stack_of_three | 32 | 3 | 100% | 6.48 | 2154.5 | 59.9 | 36.0x | 7 | 28.3 | 134.3 | 2.2x |
| 12 mixed | 16 | 3 | 100% | 8.82 | 423.2 | 38.7 | 10.9x | 11 | 29.2 | 148.7 | 3.8x |
| 12 mixed | 32 | 3 | 100% | 8.92 | 2168.5 | 62.6 | 34.7x | 11 | 31.8 | 172.4 | 2.8x |

## What it shows
- **Batching gain 1.0–3.8x on the hybrid total; speedup vs the CPU-only path now 3.0–83.9x** (previous run: 2.3–61.6x).
  Rule calls drop from 4–79 per candidate to 2–130 per *batch of 16* (e.g. ground: 64 -> 2).
- **The gain is the rule's share of the constrained phase, no more.** Multi-rule programs gain most (`12 mixed` 3.8x /
  2.8x, `11 stack of three` 3.1x / 2.2x, `08 k on floor` N=16 3.0x). Single-pin rules are already dominated by the GPU
  free phase, so 1.0–1.9x. N=32 gains are smaller because the CPU geometry grows with N while the rule cost does not.
- **`08 k on floor` N=32 gained only 1.3x, and `10 clear of` 1.2x.** After batching the rule is ~6% of the constrained
  phase (cProfile on a CPU, `08`, N=32: 18 ms of 292 ms in `_call`). The rest is NumPy geometry in `ca_projection.py`:
  `best_free` is called 112 times from the *deferral* step (line 17 of Alg. 1: free cuboids are placed so dependents
  keep a feasible target) and `_overlaps` dominates it. 25% of the `08` candidates fail and run that loop to the end.
  **That is the next floor: the constrained phase's own geometry, not the rule.**
- Beyond the rule calls nothing in the results changed (outputs identical, see above).
