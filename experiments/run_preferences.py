"""
Packing with custom human preferences (manuscript Table II).

Each suite instance (see preferences/suite.py) is solved as

  hard  : inpainting during sampling (Eq. 2), then
            DP      plain projection P_C + plain stabilization   (original submission)
            DP+CA   constraint-aware projection CA-P_C + constraint-aware stabilization
          both from the SAME diffusion candidates - only the projection differs.
  soft  : guidance during sampling (Eqs. 3-4, 16 lambda groups of 32), then P_C.

--source manual  uses the hand-written rule (f / cost) of the instance,
--source llm     uses GPT-4o generated code for the instance's command.

Selection only uses what the planner itself has (stability, and the supplied rule as a
verifier); success is then judged by the ground-truth predicate of the commanded rule.
UR is reported for constraint-satisfying packings only.

    python experiments/run_preferences.py --n-objects 5 16 32 --source manual
    python experiments/run_preferences.py --n-objects 5 16 32 --source llm --per-family 6
"""
import argparse
import multiprocessing as mp
import os
import traceback

import torch

from common import BENCH_DIR, RESULTS_DIR, ResultStore, Timer, default_device, get_model, model_for, shard

from BPP_experiments.inference import pipeline as P
from BPP_experiments.inference.ca_projection import ca_project
from BPP_experiments.preferences import llm
from BPP_experiments.preferences.rules import RuleSpec
from BPP_experiments.preferences.suite import build_suite

LLM_CACHE = os.path.join(RESULTS_DIR, "llm_cache")


def _best(fin, eligible, judge):
    """Pick the highest-UR candidate among stable & eligible ones; judge it."""
    ok = fin.stable & eligible
    if not ok.any():
        return {"returned": False, "success": False, "ur": None, "n_candidates": 0}
    idx = int(torch.where(ok, fin.ur, torch.full_like(fin.ur, -1.0)).argmax())
    return {"returned": True, "success": bool(judge[idx]), "ur": float(fin.ur[idx]),
            "n_candidates": int(ok.sum()), "acp": int(fin.count[idx]),
            "n_candidates_judged_ok": int((ok & judge).sum())}


def solve_hard(inst, spec, gt, model, cfg, device, pool, seed):
    dims1 = torch.tensor(inst["dims"], dtype=torch.float32)
    dims = dims1[None].repeat(cfg.sample_size, 1, 1).to(device)
    f = spec.build()
    out = {}
    with Timer() as t:
        x0 = P.sample_centroids(model, dims1, cfg, device, seed, inpaint_fn=f)
    out["time_sample"] = t.dt

    # --- DP: original projection, which is unaware of the inpainted cuboids ----------
    c, placed = P.project(x0, dims, "EMS")
    fin = P.finalize(c, dims, placed)
    fixed = torch.where(fin.placed[..., None], fin.centroids, x0)
    resid = (f(f(fixed, dims), dims) - fixed).abs().amax(dim=-1)
    verified = (resid <= 1e-3).all(dim=1) if isinstance(spec, llm.LLMRuleSpec) else gt.check(
        fin.centroids, dims, fin.placed)
    out["DP"] = _best(fin, verified, gt.check(fin.centroids, dims, fin.placed))

    # --- DP+CA: constraint-aware projection + stabilization --------------------------
    for tag, support in (("DP+CA", False), ("DP+CA(support)", True)):
        with Timer() as t:
            c, placed, sat, imm = ca_project(x0, dims, spec, pool=pool, require_support=support)
            fin = P.finalize(c, dims, placed, immovable=imm)
        res = _best(fin, sat, gt.check(fin.centroids, dims, fin.placed))
        res["time_post"] = t.dt
        res["n_satisfied_before_stabilization"] = int(sat.sum())
        out[tag] = res
    return out


def solve_soft(inst, cost_fn, gt, model, cfg, device, seed, verify_with_cost):
    dims1 = torch.tensor(inst["dims"], dtype=torch.float32)
    dims = dims1[None].repeat(cfg.sample_size, 1, 1).to(device)
    with Timer() as t:
        x0 = P.sample_centroids(model, dims1, cfg, device, seed, cost_fn=cost_fn)
    c, placed = P.project(x0, dims, "EMS")
    fin = P.finalize(c, dims, placed)
    judge = gt.check(fin.centroids, dims, fin.placed)
    if verify_with_cost:  # LLM: the generated cost is the only specification available
        with torch.no_grad():
            cost = cost_fn(fin.centroids, dims)
        cost = torch.where(fin.stable, cost, torch.full_like(cost, float("inf")))
        eligible = cost <= cost.min() + 1e-6
    else:
        eligible = judge
    res = _best(fin, eligible, judge)
    res["time_sample"] = t.dt
    lam = P.lambda_grid(cfg, device).flatten()
    ok = fin.stable & judge
    res["success_per_lambda"] = [int(ok[lam == v].any()) for v in lam.unique()]
    return {"DP": res}


def stratified(suite, per_family):
    if per_family is None:
        return suite
    seen, out = {}, []
    for inst in suite:
        k = seen.get(inst["family"], 0)
        if k < per_family:
            out.append(inst)
            seen[inst["family"]] = k + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-objects", nargs="+", type=int, default=[5, 16, 32])
    ap.add_argument("--source", default="manual", choices=["manual", "llm"])
    ap.add_argument("--modes", nargs="+", default=["hard", "soft"], choices=["hard", "soft"])
    ap.add_argument("--per-family", type=int, default=None, help="stratified subset: instances per family")
    ap.add_argument("--sample-size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no-api", action="store_true", help="only use cached LLM programs")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    pool = mp.get_context("fork").Pool(args.workers) if args.workers > 1 else None  # before CUDA init
    torch.set_grad_enabled(False)
    store = ResultStore(f"preferences_{args.source}{args.tag}")
    cfg = P.SamplerConfig(sample_size=args.sample_size, num_sampling_steps=args.steps)

    work = [(inst, mode) for n in args.n_objects
            for inst in stratified(build_suite(BENCH_DIR, n), args.per_family) for mode in args.modes]
    for inst, mode in shard(work, args.shard):
        key = f"{inst['id']}|{mode}"
        if key in store.done:
            continue
        gt = RuleSpec(inst["rules"])
        model = get_model(model_for(inst["n_objects"]), args.device)
        seed = int(inst["id"].split("-")[1]) + 7919 * inst["n_objects"]
        row = {"id": inst["id"], "n_objects": inst["n_objects"], "mode": mode, "category": inst["category"],
               "family": inst["family"], "n_rules": inst["n_rules"], "command": inst["command"]}
        try:
            if args.source == "manual":
                if mode == "hard":
                    row.update(solve_hard(inst, gt, gt, model, cfg, args.device, pool, seed))
                else:
                    row.update(solve_soft(inst, gt.cost(), gt, model, cfg, args.device, seed, False))
            else:
                code = llm.generate_code(inst["command"], mode, LLM_CACHE, allow_api=not args.no_api)
                if code is None:
                    continue
                row["program"] = llm.classify_program(code, mode, gt, inst["dims"])
                if mode == "hard":
                    row.update(solve_hard(inst, llm.LLMRuleSpec(code), gt, model, cfg, args.device, pool, seed))
                else:
                    row.update(solve_soft(inst, llm.LLMCostSpec(code).cost(), gt, model, cfg, args.device, seed, True))
        except Exception as exc:  # generated program failed inside the pipeline
            if args.source == "manual":
                raise
            row["pipeline_error"] = repr(exc)[:300]
            row["traceback"] = traceback.format_exc()[-600:]
        store.add(key, row)
        brief = {k: (v["success"], v["ur"] and round(v["ur"], 3)) for k, v in row.items()
                 if isinstance(v, dict) and "success" in v}
        print(key, inst["family"], brief, row.get("program", {}).get("outcome", ""),
              row.get("pipeline_error", ""), flush=True)


if __name__ == "__main__":
    main()
