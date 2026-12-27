# Constraint-aware path with Claude-written rule programs — Tesla T4 box (4 vCPU)

Recorded 2026-12-28. Environment as in `ca_projection_t4.md` (g4dn.xlarge, T4, driver 610.57.04, CUDA 12.6, torch 2.5.1+cu124).

**Provenance.** The 12 programs in `scripts/claude_rules/` were written by Claude following the repo's `PROJECT_PROMPT`
(`src/BPP_experiments/prompts.py`, with its scene conventions) for natural-language commands; each file starts with its
command. They are **not GPT-4o output**: no API key was used and none is cached. They are more realistic than the
earlier stand-ins (`ca_generated_rules_t4.md`) but still a proxy: GPT-4o may write more verbose or loop-heavier code.
Two programs use a short Python loop over a fixed list of names (`06`, `11`); `08` uses `topk`/`gather`.

**Command:** `python scripts/profile_llm_rules.py --n 16 32 --candidates 16 --codes-dir scripts/claude_rules`
(16 candidates of one instance, inpainted with the rule first; 1 CPU worker; `require_support=True`; times in ms).
Columns are as in `ca_generated_rules_t4.md`.

| program (command) | N | cons | ->free | analyze | f calls | f ms/call | phase1/cand | in rule | full CPU/cand | hybrid B total | CPU-only B total | speedup |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 01 ground | 16 | 1 | 100% | 6.4 | 4.0 | 0.047 | 0.78 | 24% | 20.45 | 15.8 | 327.2 | 20.7x |
| 01 ground | 32 | 1 | 100% | 2.1 | 4.0 | 0.045 | 0.79 | 23% | 132.57 | 37.3 | 2121.2 | 56.9x |
| 02 left wall | 16 | 1 | 100% | 0.8 | 4.0 | 0.046 | 0.72 | 25% | 20.45 | 15.4 | 327.1 | 21.2x |
| 02 left wall | 32 | 1 | 100% | 1.4 | 4.0 | 0.049 | 0.80 | 25% | 136.26 | 35.4 | 2180.1 | 61.6x |
| 03 corner | 16 | 1 | 100% | 1.0 | 4.0 | 0.096 | 0.93 | 41% | 20.60 | 18.9 | 329.7 | 17.5x |
| 03 corner | 32 | 1 | 100% | 1.6 | 4.0 | 0.095 | 0.95 | 40% | 134.92 | 39.6 | 2158.7 | 54.5x |
| 04 on top | 16 | 2 | 100% | 1.3 | 8.0 | 0.163 | 2.63 | 50% | 21.43 | 46.8 | 342.9 | 7.3x |
| 04 on top | 32 | 2 | 100% | 1.9 | 8.0 | 0.165 | 2.68 | 49% | 131.62 | 68.8 | 2105.9 | 30.6x |
| 05 right of | 16 | 2 | 100% | 1.6 | 8.0 | 0.226 | 3.12 | 58% | 21.48 | 54.9 | 343.6 | 6.3x |
| 05 right of | 32 | 2 | 100% | 2.2 | 8.0 | 0.232 | 3.24 | 57% | 131.64 | 76.0 | 2106.3 | 27.7x |
| 06 left half | 16 | 2 | 100% | 1.2 | 12.0 | 0.120 | 3.11 | 46% | 23.31 | 54.2 | 373.0 | 6.9x |
| 06 left half | 32 | 2 | 100% | 1.8 | 12.0 | 0.121 | 3.17 | 46% | 139.69 | 79.6 | 2235.1 | 28.1x |
| 07 same level | 16 | 2 | 100% | 1.0 | 12.0 | 0.071 | 2.41 | 35% | 20.65 | 42.5 | 330.4 | 7.8x |
| 07 same level | 32 | 2 | 100% | 1.5 | 12.0 | 0.071 | 2.49 | 34% | 122.31 | 65.0 | 1957.0 | 30.1x |
| 08 k on floor | 16 | 4 | 100% | 1.5 | 39.2 | 0.169 | 12.51 | 53% | 29.26 | 202.8 | 468.2 | 2.3x |
| 08 k on floor | 32 | 4 | 75% | 2.1 | 79.2 | 0.209 | 63.02 | 26% | 150.96 | 1041.5 | 2415.4 | 2.3x |
| 09 height cap | 16 | 1 | 100% | 1.1 | 4.0 | 0.108 | 0.99 | 44% | 20.27 | 20.4 | 324.3 | 15.9x |
| 09 height cap | 32 | 1 | 100% | 1.7 | 4.0 | 0.107 | 1.02 | 42% | 133.41 | 40.7 | 2134.6 | 52.4x |
| 10 clear of | 16 | 2 | 81% | 1.4 | 17.8 | 0.190 | 9.50 | 36% | 27.77 | 156.7 | 444.3 | 2.8x |
| 10 clear of | 32 | 2 | 88% | 2.0 | 22.5 | 0.204 | 24.35 | 19% | 145.08 | 421.8 | 2321.3 | 5.5x |
| 11 stack of three | 16 | 3 | 100% | 1.8 | 14.0 | 0.274 | 6.35 | 60% | 24.57 | 107.0 | 393.1 | 3.7x |
| 11 stack of three | 32 | 3 | 100% | 2.4 | 14.0 | 0.273 | 6.40 | 60% | 133.17 | 129.1 | 2130.7 | 16.5x |
| 12 mixed | 16 | 3 | 100% | 1.7 | 22.0 | 0.256 | 8.78 | 64% | 26.40 | 144.8 | 422.4 | 2.9x |
| 12 mixed | 32 | 3 | 100% | 2.3 | 22.0 | 0.256 | 8.86 | 64% | 135.46 | 167.9 | 2167.3 | 12.9x |

## What it shows
- **Speedup 2.3–61.6x**, matching the stand-in range (2.1–59.6x). Simple rules (one or two pinned cuboids, 4–12 rule
  calls) are 6–62x; the constrained phase is 0.7–3.2 ms per candidate and the GPU free phase dominates what is left.
- **The rule is 19–64% of the constrained phase** (stand-ins: 20–56% for vectorized programs). One call costs
  0.05–0.27 ms; cost grows with the number of tensor ops, not with N. No program here needed the 1.8–3.6 ms/call that the
  pairwise-loop stand-in showed, so that worst case did not occur with Claude-style code.
- **Where it stays slow:** commands that make the constrained phase search or retry. `08 k on floor` makes 39–79 rule
  calls per candidate (phase 1 = 12.5 / 63 ms) and `10 clear of` ~18–23. They are 2.3–5.5x, and phase 1 is the floor:
  at N=32, `08` spends 63 ms/candidate x 16 = ~1 s on the CPU out of 1.04 s. Batching rule calls across candidates
  (TODO) targets exactly these.
- **Candidates that fail the constrained phase** (`->free` < 100%: `08` N=32 75%, `10` 81% / 88%) stop on the CPU:
  no valid placement exists for a pinned cuboid, so the loop ends with the rest unplaced and `satisfied=False`
  (`ca_projection.py`, "line 18"). They never reach the GPU, the CPU-only path behaves the same, and their time is in the totals.
- Feasibility: `->free` of 100% for the other programs confirms the rules are satisfiable for this instance (an earlier
  draft of `11`, stacking blue on red, was 0% at N=16 under the 60% support rule and was replaced by a feasible variant).
- Output equality: for all 12 programs at N = 16 and 32, `ca_project` with the GPU free phase (`BPP_CA_CUDA=1`) and
  with it off (`BPP_CA_CUDA=0`) returned `torch.equal` outputs (24/24, 0 mismatches), in addition to
  `tests/test_ca_hybrid_parity.py` (60 tests) and the 192-case sweep.
