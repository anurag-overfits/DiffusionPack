"""
Generate the GPT-4o programs for the preference suite and classify each one against the
ground-truth rule.  No sampling is involved, so this runs anywhere; responses
are cached under results/llm_cache and reused by run_preferences.py --source llm.

    python experiments/run_llm_codegen.py --n-objects 16 32 --per-family 6
"""
import argparse
import collections
import os
from concurrent.futures import ThreadPoolExecutor

from common import BENCH_DIR, RESULTS_DIR, ResultStore

from BPP_experiments.preferences import llm
from BPP_experiments.preferences.rules import RuleSpec
from BPP_experiments.preferences.suite import build_suite
from run_preferences import stratified

LLM_CACHE = os.path.join(RESULTS_DIR, "llm_cache")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-objects", nargs="+", type=int, default=[16, 32])
    ap.add_argument("--per-family", type=int, default=6)
    ap.add_argument("--modes", nargs="+", default=["hard", "soft"])
    ap.add_argument("--no-api", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    store = ResultStore("llm_programs")
    work = [(inst, mode) for n in args.n_objects
            for inst in stratified(build_suite(BENCH_DIR, n), args.per_family) for mode in args.modes]
    work = [(i, m) for i, m in work if f"{i['id']}|{m}" not in store.done]

    def gen(job):
        inst, mode = job
        return llm.generate_code(inst["command"], mode, LLM_CACHE, allow_api=not args.no_api)

    with ThreadPoolExecutor(args.threads) as ex:
        codes = list(ex.map(gen, work))
    for (inst, mode), code in zip(work, codes):
        if code is None:
            continue
        res = llm.classify_program(code, mode, RuleSpec(inst["rules"]), inst["dims"])
        store.add(f"{inst['id']}|{mode}", {
            "id": inst["id"], "n_objects": inst["n_objects"], "mode": mode, "family": inst["family"],
            "category": inst["category"], "command": inst["command"], "code": code, **res})
    rows = store.rows()
    print(len(rows), "programs:", dict(collections.Counter(r["outcome"] for r in rows)))


if __name__ == "__main__":
    main()
