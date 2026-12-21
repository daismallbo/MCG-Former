"""Aggregate test predictions across cases first, then across independent fits."""
import csv
from statistics import mean, stdev

from .metrics import score
from .protocol import FOLDS, STARTS

METRICS = ("ae", "rmse", "mae")


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(dataset, cells, seeds, predictions, mode, output):
    keys = [(s, c, t) for s in seeds for c in FOLDS[dataset] for t in STARTS[dataset]]
    if set(keys) != set(predictions):
        raise ValueError("Incomplete or unexpected test cases")
    rows, curves = [], []
    for seed, name, start in keys:
        raw, curve = predictions[seed, name, start]
        cell = cells[name]
        case = dict(dataset=dataset, mode=mode, seed=seed, battery=name, start=start)
        metrics = score(cell, start, raw, curve)
        rows.append({**case, **metrics})
        for step, y in enumerate(curve, 1):
            cycle = start + step
            scored = step <= metrics["scored_steps"]
            true = float(cell.soh[cycle - 1]) if scored else None
            curves.append(dict(**case, step=step, cycle=cycle, predicted_soh=float(y),
                               observed_soh=true, scored=int(scored)))
    by_seed = []
    for seed in seeds:
        subset = [r for r in rows if r["seed"] == seed]
        by_seed.append(dict(dataset=dataset, mode=mode, seed=seed, cases=len(subset),
                            **{k: mean(r[k] for r in subset) for k in METRICS}))
    summary = dict(dataset=dataset, mode=mode, seeds=len(seeds), records=len(rows))
    for metric in METRICS:
        values = [r[metric] for r in by_seed]
        summary[metric + "_mean"] = mean(values)
        summary[metric + "_sd"] = stdev(values) if len(values) > 1 else None
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "predictions.csv", rows)
    write_csv(output / "trajectories.csv", curves)
    write_csv(output / "by_seed.csv", by_seed)
    write_csv(output / "summary.csv", [summary])
    print(f"{dataset.upper()} | {mode} | {len(rows)} records", flush=True)
    for k in METRICS:
        m, sd = summary[k + "_mean"], summary[k + "_sd"]
        print(f"  {k.upper()}: {m:.6f}" + (f" +/- {sd:.6f}" if sd is not None else ""))
    return summary
