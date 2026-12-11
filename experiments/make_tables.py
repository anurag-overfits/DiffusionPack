"""
Aggregate results/*.jsonl into results/RESULTS.md.

    python experiments/make_tables.py
"""
import collections
import math
import os

import numpy as np

from common import BENCH_DIR, DATASETS, RESULTS_DIR, ResultStore

from BPP_experiments.preferences.suite import build_suite

DS = list(DATASETS)

ROW_NAMES = {
    "uniform+CP": "Uniform random + CP", "uniform+EP": "Uniform random + EP", "uniform+EMS": "Uniform random + EMS",
    "gaussian+CP": "Gaussian noise x_T + CP", "gaussian+EP": "Gaussian noise x_T + EP",
    "gaussian+EMS": "Gaussian noise x_T + EMS", "diffusion+None": "Diffusion-Only",
    "diffusion+CP": "Diffusion-CP", "diffusion+EP": "Diffusion-EP", "diffusion+EMS": "Diffusion-EMS",
}
TIMING_ROWS = {"last250": "Each step", "last10": "Last-10 steps", "last5": "Last-5 steps", "last2": "Last-2 steps"}


def pm(values, scale=100.0, digits=1):
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return "-"
    return f"{scale * v.mean():.{digits}f}±{scale * v.std():.{digits}f}"


def table_unconstrained(out):
    rows = ResultStore("unconstrained").rows()
    if not rows:
        return
    n_inst = collections.Counter((r["dataset"], r["seed"]) for r in rows)
    out.append("## Projection-only controls and projection variants (manuscript Table I)\n")
    out.append("Identical downstream pipeline (projection, stabilization, 60 % support filter, best-of-512, "
               "each metric from the candidate that maximizes it); only the centroid source / keypoint type "
               "changes. Mean ± std over the 5 dataset seeds of the per-seed mean.\n")
    out.append("Instances per dataset seed: " + ", ".join(
        f"{d}: {sorted({n_inst[(d, s)] for s in {r['seed'] for r in rows if r['dataset'] == d}})}" for d in DS
        if any(r["dataset"] == d for r in rows)) + "\n")
    head = "| Method | Time (s) | " + " | ".join(f"{d} UR | {d} PD | {d} ACP" for d in DS) + " |"
    out.append(head)
    out.append("|" + "---|" * (2 + 3 * len(DS)))
    for key, label in ROW_NAMES.items():
        cells = []
        for di, d in enumerate(DS):
            per_seed = collections.defaultdict(list)
            for r in rows:
                if r["dataset"] == d and key in r:
                    per_seed[r["seed"]].append(r[key])
            if not per_seed:
                cells += ["-", "-", "-"]
                continue
            ur = [np.nanmean([x["ur"] for x in v]) for v in per_seed.values()]
            pdv = [np.nanmean([x["pd"] for x in v]) for v in per_seed.values()]
            acp = [np.nanmean([x["acp"] for x in v]) for v in per_seed.values()]
            cells += [pm(ur), pm(pdv), f"{np.mean(acp):.1f}"]
        t = [(r["time_sample"] if key.startswith("diffusion") else 0.0) + r[key]["time_post"]
             for r in rows if r["dataset"].endswith("32") and key in r and _on_gpu(r)]
        tcell = f"{np.mean(t):.2f}" if t else "-"
        out.append(f"| {label} | {tcell} | " + " | ".join(cells) + " |")
    out.append("")
    # PD relative to what the instance can reach
    out.append("**Packing density relative to the instance.** PD = placed volume / container volume. The "
               "table below divides PD by min(1, total item volume) of the instance, i.e. 100 % = everything "
               "that can be packed is packed.\n")
    out.append("| Method | " + " | ".join(f"{d} PD / max" for d in DS) + " |")
    out.append("|" + "---|" * (1 + len(DS)))
    for key, label in ROW_NAMES.items():
        cells = []
        for d in DS:
            per_seed = collections.defaultdict(list)
            for r in rows:
                if r["dataset"] == d and key in r:
                    per_seed[r["seed"]].append(r[key]["pd"] / min(1.0, r["total_volume"]))
            cells.append(pm([np.nanmean(v) for v in per_seed.values()]) if per_seed else "-")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")
    # headline gap: diffusion prior vs strongest no-prior control
    gaps = []
    for d in DS:
        dr = [r for r in rows if r["dataset"] == d]
        if not dr:
            continue
        best_c = max(np.nanmean([r[k]["ur"] for r in dr]) for k in ROW_NAMES if not k.startswith("diffusion"))
        best_cp = max(np.nanmean([r[k]["pd"] for r in dr]) for k in ROW_NAMES if not k.startswith("diffusion"))
        gaps.append(f"{d}: +{100 * (np.nanmean([r['diffusion+EMS']['ur'] for r in dr]) - best_c):.1f} UR, "
                    f"+{100 * (np.nanmean([r['diffusion+EMS']['pd'] for r in dr]) - best_cp):.1f} PD")
    out.append("Diffusion-EMS vs the strongest no-prior control: " + "; ".join(gaps) + "\n")


def table_timing(out):
    rows = ResultStore("timing").rows()
    base = ResultStore("unconstrained").rows()
    if not rows:
        return
    out.append("## When to project (UR, %)\n")
    out.append("EMS projection applied during the last k denoising steps. n = instances.\n")
    out.append("| Method | " + " | ".join(DS) + " |")
    out.append("|" + "---|" * (1 + len(DS)))

    def line(label, getter):
        cells = []
        for di, d in enumerate(DS):
            per_seed = collections.defaultdict(list)
            for r in getter(d):
                per_seed[r[0]].append(r[1])
            vals = [np.nanmean(v) for v in per_seed.values()]
            n = sum(len(v) for v in per_seed.values())
            cells.append(f"{pm(vals)} n={n}" if vals else "-")
        out.append(f"| {label} | " + " | ".join(cells) + " |")

    line("No projections", lambda d: [(r["seed"], r["diffusion+None"]["ur"]) for r in base if r["dataset"] == d])
    for key, label in TIMING_ROWS.items():
        if any(key in r for r in rows):
            line(label, lambda d, key=key: [(r["seed"], r[key]["ur"]) for r in rows if r["dataset"] == d and key in r])
    line("Final step", lambda d: [(r["seed"], r["diffusion+EMS"]["ur"]) for r in base if r["dataset"] == d])
    out.append("")


def _on_gpu(r):
    """Timings are only reported for GPU runs (rows from the CPU-only passes take minutes to sample)."""
    return r.get("device", "cuda" if r.get("time_sample", 0) < 100 else "cpu") != "cpu"


def _sr_ur(rows, variant):
    n = len(rows)
    if n == 0:
        return None
    succ = [r for r in rows if variant in r and r[variant]["success"]]
    sr = 100.0 * len(succ) / n
    ur = np.array([r[variant]["ur"] for r in succ]) * 100
    ci = 196 * math.sqrt(max(sr / 100 * (1 - sr / 100), 1e-9) / n)
    urs = f"{ur.mean():.1f}±{ur.std() / math.sqrt(len(ur)):.1f}" if len(ur) else "-"
    return sr, ci, urs, n


def table_preferences(out):
    stores = {"manual": ResultStore("preferences_manual").rows(), "llm": ResultStore("preferences_llm").rows()}
    if not any(stores.values()):
        return
    out.append("## Custom human preferences (manuscript Table II)\n")
    out.append("SR = % of instances for which the planner returns a stable packing that satisfies the commanded "
               "preference (ground-truth predicate); ±: 95 % binomial half-width. UR (mean ± s.e.m.) over "
               "satisfying packings only. DP = original projection, "
               "+CA = constraint-aware projection and stabilization (Algorithm 1), "
               "+CA(s) = same with the optional support test for constrained cuboids.\n")
    out.append("| Source | Mechanism | Variant | #Obj | n | SR | UR |")
    out.append("|---|---|---|---|---|---|---|")
    summary = {}
    for source, rows in stores.items():
        for mode, variants in (("hard", ["DP", "DP+CA", "DP+CA(support)"]), ("soft", ["DP"])):
            for variant in variants:
                for n_obj in (5, 16, 32):
                    sel = [r for r in rows if r["mode"] == mode and r["n_objects"] == n_obj]
                    res = _sr_ur(sel, variant)
                    if res is None:
                        continue
                    sr, ci, urs, n = res
                    name = {"DP": "DP" if mode == "hard" else "DP (guidance)", "DP+CA": "DP +CA",
                            "DP+CA(support)": "DP +CA(s)"}[variant]
                    out.append(f"| {source} | {mode} | {name} | {n_obj} | {n} | {sr:.1f}±{ci:.1f} | {urs} |")
                    summary[(source, mode, variant, n_obj)] = sr
    out.append("")
    out.append("Total SR (mean of hard +CA and soft):\n")
    for source in stores:
        cells = []
        for n_obj in (5, 16, 32):
            h, s = summary.get((source, "hard", "DP+CA", n_obj)), summary.get((source, "soft", "DP", n_obj))
            if h is not None and s is not None:
                cells.append(f"{n_obj} objects: {(h + s) / 2:.1f}")
        if cells:
            out.append(f"- {source}: " + "; ".join(cells))
    out.append("")
    # per family breakdown (manual)
    rows = stores["manual"]
    if rows:
        out.append("### Success rate by rule family (manual rules, all object counts pooled)\n")
        out.append("| Category | Family | n | hard DP | hard DP+CA | hard DP+CA(s) | soft |")
        out.append("|---|---|---|---|---|---|---|")
        fams = []
        for r in rows:
            if (r["category"], r["family"]) not in fams:
                fams.append((r["category"], r["family"]))
        for cat, fam in fams:
            h = [r for r in rows if r["family"] == fam and r["mode"] == "hard"]
            s = [r for r in rows if r["family"] == fam and r["mode"] == "soft"]
            f = lambda sel, v: f"{100 * np.mean([r[v]['success'] for r in sel]):.0f}" if sel else "-"
            out.append(f"| {cat} | {fam} | {len(h)} | {f(h, 'DP')} | {f(h, 'DP+CA')} | {f(h, 'DP+CA(support)')} | {f(s, 'DP')} |")
        out.append("")


def table_suite(out):
    out.append("## Constraint load and composition of the regenerated suite\n")
    out.append("| Category | Families | 5 | 16 | 32 |")
    out.append("|---|---|---|---|---|")
    suites = {n: build_suite(BENCH_DIR, n) for n in (5, 16, 32)}
    cats = collections.OrderedDict()
    for inst in suites[16]:
        cats.setdefault(inst["category"], []).append(inst["family"])
    for cat, fams in cats.items():
        counts = [sum(i["category"] == cat for i in suites[n]) for n in (5, 16, 32)]
        out.append(f"| {cat} | {', '.join(dict.fromkeys(fams))} | " + " | ".join(map(str, counts)) + " |")
    for label, test, _ in (("1 rule", lambda k: k == 1, None), ("2 rules", lambda k: k == 2, None),
                               (">= 3 rules", lambda k: k >= 3, None)):
        counts = [sum(test(i["n_rules"]) for i in suites[n]) for n in (5, 16, 32)]
        out.append(f"| Constraints per instance | {label} | " + " | ".join(str(c) for c in counts) + " |")
    out.append("")


def table_llm(out):
    rows = ResultStore("llm_programs").rows()
    if not rows:
        return
    out.append("## Outcome of GPT-4o code generation\n")
    out.append("Automatic classification of every generated program against the ground-truth rule on random "
               "probe layouts (see `preferences/llm.py::classify_program`). No manual correction.\n")
    main = [r for r in rows if r["n_objects"] in (16, 32)]
    out.append(f"| Outcome | 16+32 objects (n={len(main)}) | 5 objects (n={len(rows) - len(main)}) |")
    out.append("|---|---|---|")
    c_main = collections.Counter(r["outcome"] for r in main)
    c_five = collections.Counter(r["outcome"] for r in rows if r["n_objects"] == 5)
    for k in ("runtime_error", "incorrect_interpretation", "semantic_error", "shape_or_numerical", "partial", "ok"):
        out.append(f"| {k} | {c_main.get(k, 0)} | {c_five.get(k, 0)} |")
    out.append("")
    out.append("By mechanism (16+32): " + "; ".join(
        f"{m}: " + ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(
            r["outcome"] for r in main if r["mode"] == m).items())) for m in ("hard", "soft")) + "\n")


def main():
    out = ["# DiffusionPack - experiment results\n",
           "Generated by `experiments/make_tables.py` from `results/*.jsonl`.\n"]
    for fn in (table_unconstrained, table_timing, table_preferences, table_suite, table_llm):
        fn(out)
    path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
