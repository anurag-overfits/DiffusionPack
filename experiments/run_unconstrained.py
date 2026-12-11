"""
Unconstrained packing: projection-only controls, the Diffusion-Only / CP / EP / EMS rows
of manuscript Table I, and the projection-timing ablation.

For every instance the diffusion sample x_0 is drawn ONCE and shared by all projection
methods, so rows differ only in the stage being ablated:

    diffusion  x  {EMS, EP, CP, None}                 learned prior
    uniform    x  {EMS, EP, CP}                       centroids ~ U([0,1]^3)
    gaussian   x  {EMS, EP, CP}                       centroids = x_T ~ N(0, I)
    timing     :  EMS projection during the last k denoising steps (k = 2, 5, 10, all)

Everything downstream (stabilization, 60 % support filter, best-of-512 per metric) is
`pipeline.finalize` + `pipeline.select_best` for all rows.

    python experiments/run_unconstrained.py --n-per-file 40
    python experiments/run_unconstrained.py --timing 2 5 10 250 --n-per-file 10
"""
import argparse

import torch

from common import DATASETS, SEEDS, ResultStore, Timer, default_device, get_model, instance_dims, shard

from BPP_experiments.inference import pipeline as P

METHODS = ["EMS", "EP", "CP", "None"]


def evaluate(cents, dims, method):
    with Timer() as t:
        c, placed = P.project(cents, dims, method)
        fin = P.finalize(c, dims, placed, xy_overlap_tolerance=1e-3 if method == "None" else 0.05)
        best = P.select_best(fin)
    best["time_post"] = t.dt
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--n-per-file", type=int, default=40)
    ap.add_argument("--sample-size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--sampler", default="ddpm", choices=["ddpm", "ddim"])
    ap.add_argument("--timing", nargs="*", type=int, default=None,
                    help="run the projection-timing ablation for these k instead of the main table")
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    name = ("timing" if args.timing is not None else "unconstrained") + args.tag
    store = ResultStore(name)
    cfg = P.SamplerConfig(sample_size=args.sample_size, num_sampling_steps=args.steps, sampler=args.sampler)
    work = [(d, s, i) for d in args.datasets for s in args.seeds for i in range(args.n_per_file)]
    for dataset, seed, idx in shard(work, args.shard):
        key = f"{dataset}|{seed}|{idx}"
        if key in store.done:
            continue
        dims1 = instance_dims(dataset, seed, idx)
        model = get_model(DATASETS[dataset][1], args.device)
        dims = dims1[None].repeat(cfg.sample_size, 1, 1).to(args.device)
        inst_seed = seed * 100003 + idx
        row = {"dataset": dataset, "seed": seed, "idx": idx, "n_items": int(dims1.shape[0]),
               "total_volume": float(dims1.prod(dim=1).sum())}

        if args.timing is not None:
            for k in args.timing:
                def hook(i, x, d, k=k):
                    # projection for t < T_proj; the final step is projected below
                    return P.project(x, d, "EMS")[0] if 0 < i < k else x

                with Timer() as t:
                    x0 = P.sample_centroids(model, dims1, cfg, args.device, inst_seed, step_hook=hook)
                res = evaluate(x0, dims, "EMS")
                res["time_sample"] = t.dt
                row[f"last{k}"] = res
        else:
            with Timer() as t:
                x0 = P.sample_centroids(model, dims1, cfg, args.device, inst_seed)
            row["time_sample"] = t.dt
            row["device"] = str(args.device)
            for m in METHODS:
                row[f"diffusion+{m}"] = evaluate(x0, dims, m)
            if not args.no_controls:
                sources = {
                    "uniform": P.uniform_centroids(dims1, cfg.sample_size, args.device, inst_seed),
                    "gaussian": P.gaussian_centroids(dims1, cfg.sample_size, args.device, inst_seed),
                }
                for sname, src in sources.items():
                    for m in ("EMS", "EP", "CP"):
                        row[f"{sname}+{m}"] = evaluate(src, dims, m)
        store.add(key, row)
        shown = {k: round(v["ur"], 3) for k, v in row.items() if isinstance(v, dict)}
        print(key, shown, flush=True)


if __name__ == "__main__":
    main()
