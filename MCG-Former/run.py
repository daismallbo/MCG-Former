"""Train and test MCG-Former on NASA and CALCE in separate outer folds."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from mcgformer.data import load_cells
from mcgformer.protocol import FOLDS, SEEDS, config, groups, splits
from mcgformer.report import report, write_csv

ROOT = Path(__file__).resolve().parent


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["train", "test", "smoke"], default="train",
                   help="train and evaluate, evaluate checkpoints, or quick wiring test")
    p.add_argument("--dataset", choices=["both", "nasa", "calce"], default="both")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = p.parse_args()
    if args.threads < 1 or len(set(args.seeds)) != len(args.seeds) or any(
            s < 0 or s > 2**32 - 1000 for s in args.seeds):
        p.error("Use positive thread count and distinct valid base seeds.")
    if args.mode == "smoke":
        args.seeds = args.seeds[:1]
        print("SMOKE ONLY: one seed, two minibatches per fold. Not for reporting.")
    return args


def run_models(args, dataset, cells, output):
    from mcgformer.training import get_model, predict
    predictions, audit = {}, []
    smoke = args.mode == "smoke"
    checkpoints = args.output / ("smoke_weights" if smoke else "weights") / dataset
    fingerprints = {c: hashlib.sha256((args.data / dataset / (c + ".npz")).read_bytes()).hexdigest()
                    for c in cells}
    for base in args.seeds:
        for test in FOLDS[dataset]:
            cfg = config(dataset, test)
            for starts in groups(dataset):
                group = "_".join(map(str, starts))
                ensemble = []
                for train, val, seed in splits(dataset, test, base):
                    path = checkpoints / str(base) / test / group / (val + ".pt")
                    split = dict(dataset=dataset, base_seed=base, test=test, validation=val,
                                 train="+".join(train), seed=seed, starts=group)
                    identity = dict(**split, config=asdict(cfg), data=fingerprints, smoke=smoke)
                    print(f"{dataset} | seed={base} test={test} start={group} val={val}", flush=True)
                    model, meta = get_model([cells[n] for n in train], cells[val], starts, cfg,
                                            args.device, seed, path, identity, args.mode)
                    audit.append(dict(**split, **meta))
                    ensemble.append(model)
                for start in starts:
                    predictions[base, test, start] = predict(
                        ensemble, cells[test], start, cfg, args.device)
                write_csv(output / "inner_validation.csv", audit)
    return predictions


def main():
    args = arguments()
    datasets = ("nasa", "calce") if args.dataset == "both" else (args.dataset,)
    data = {ds: load_cells(args.data, ds) for ds in datasets}
    meta = dict(mode=args.mode, seeds=args.seeds, numpy=np.__version__, python=platform.python_version())
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    meta.update(torch=str(torch.__version__), device=args.device, threads=args.threads)
    # Disjoint reports for smoke, trained, and inference-only runs.
    tag = "all_seeds" if tuple(args.seeds) == SEEDS else "_".join(map(str, args.seeds))
    dest = args.output / args.mode / tag / args.dataset
    totals = []
    for ds, cells in data.items():
        out = dest / ds
        out.mkdir(parents=True, exist_ok=True)
        settings = dict(**meta, dataset=ds, eol={c: x.eol for c, x in cells.items()},
                        folds={c: asdict(config(ds, c)) for c in cells})
        (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        preds = run_models(args, ds, cells, out)
        totals.append(report(ds, cells, args.seeds, preds, args.mode, out))
    write_csv(dest / "summary.csv", totals)
    print("Summary:", dest / "summary.csv")


if __name__ == "__main__":
    main()
