"""Rebuild the catalog analysis from the two published measurement tables."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

from figures import plot

SCHEDULES = ("uniform", "warmup")
CRITICAL = 2.7764451051977987  # t(.975, 4), for the five paired seeds


def sustained(step, condition, length=3):
    """First of at least length consecutive matching observations."""
    return next(
        (int(step[i]) for i in range(len(step) - length + 1) if all(condition[i : i + length])),
        None,
    )


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_results(folder):
    curves = np.genfromtxt(
        folder / "curves.csv", names=True, delimiter=",", dtype=None, encoding="utf8"
    )
    seeds = sorted(set(curves["seed"]))
    runs = {}
    steps = None
    for schedule in SCHEDULES:
        for seed in seeds:
            data = curves[(curves["seed"] == seed) & (curves["schedule"] == schedule)]
            if len(data) == 0 or data["step"][0] != 0 or (np.diff(data["step"]) <= 0).any():
                raise ValueError(f"Missing or unordered observations for {schedule}-{seed}")
            if steps is not None and not np.array_equal(steps, data["step"]):
                raise ValueError("Runs have different evaluation schedules")
            steps = data["step"]
            runs[schedule, seed] = data
    if not runs or len(curves) != len(steps) * len(runs):
        raise ValueError("Expected matched pairs of uniform and warmup runs")

    isolated = {key: {} for key in runs}
    with (folder / "isolated.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["schedule"], int(row["seed"])
            group = row["group"]
            if key not in runs or group in isolated[key]:
                raise ValueError(f"Unexpected or duplicate isolated scores for {key}")
            isolated[key][group] = int(row["correct"]), int(row["prompts"])
    if any(set(groups) != {"subset", "rest", "novel"} for groups in isolated.values()):
        raise ValueError("Missing isolated scores")
    return runs, isolated, seeds


def summarize(runs, isolated, baseline):
    summary = {}
    for key, data in runs.items():
        schedule, seed = key
        hits, total = map(sum, zip(isolated[key]["subset"], isolated[key]["rest"]))
        summary[key] = dict(
            schedule=schedule,
            seed=seed,
            below_baseline_5pct=sustained(data["step"], data["known_loss"] <= 0.95 * baseline),
            recall_10pct=sustained(data["step"], data["known_acc"] >= 0.10),
            **{
                k: float(data[k][-1])
                for k in data.dtype.names
                if k.startswith(("known_", "novel_", "subset_", "rest_"))
            },
            isolated_acc=hits / total,
            seconds=round(float(data["seconds"][-1]), 2),
        )
    return summary


def estimate(metric, unit, pairs):
    uniform, warmup = zip(*pairs)
    differences = [w - u for u, w in pairs]
    n = len(differences)
    mean = statistics.mean(differences)
    # Keep single-pair replays useful without reporting an interval for one model.
    radius = CRITICAL * statistics.stdev(differences) / math.sqrt(n) if n == 5 else None
    return {
        "metric": metric,
        "unit": unit,
        "pairs": n,
        "uniform": statistics.mean(uniform),
        "warmup": statistics.mean(warmup),
        "difference": mean,
        "low95": mean - radius if radius is not None else None,
        "high95": mean + radius if radius is not None else None,
        "min_difference": min(differences),
        "max_difference": max(differences),
    }


def estimates(runs, summary, seeds, switch):
    rows = []
    for k in (
        "recall_10pct",
        "below_baseline_5pct",
        "known_loss",
        "known_acc",
        "known_first",
        "isolated_acc",
        "novel_acc",
        "novel_confidence",
        "novel_wrong50",
    ):
        unit = "steps" if k.endswith("pct") else "nats" if k.endswith("loss") else "fraction"
        pairs = [[summary[s, seed][k] for s in SCHEDULES] for seed in seeds]
        # Never silently drop a model that did not reach a threshold.
        if all(None not in pair for pair in pairs):
            rows.append(estimate(k, unit, pairs))
    grid = next(iter(runs.values()))["step"]
    after = grid[grid > switch]
    for step, fields in (
        (switch, ("subset_acc", "rest_acc")),
        (after[0], ("subset_acc",)),
        (4 * switch, ("known_acc", "rest_acc")),
    ):
        if step not in grid:
            continue
        i = grid.tolist().index(step)
        for k in fields:
            pairs = [[float(runs[s, seed][k][i]) for s in SCHEDULES] for seed in seeds]
            rows.append(estimate(f"{k}_{step}", "fraction", pairs))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("../results"))
    parser.add_argument("--out", type=Path, default=Path("_output/from_csv"))
    args = parser.parse_args()
    runs, isolated, seeds = read_results(args.results)
    settings = json.loads((args.results / "settings.json").read_text())
    switch = settings["warm_steps"]
    if not 0 < switch < settings["steps"]:
        raise ValueError("Expected a switch during training")
    for key, data in runs.items():
        if data["step"][-1] != settings["steps"] or switch not in data["step"]:
            raise ValueError(f"Missing expansion or final step for {key}")
        if not np.array_equal(
            data["tokens"], data["step"] * settings["model"]["length"] * settings["batch"]
        ):
            raise ValueError(f"Unexpected token budget for {key}")
    summary = summarize(runs, isolated, settings["baseline"])
    tables, images = args.out / "results", args.out / "images"
    for folder in (tables, images):
        folder.mkdir(parents=True, exist_ok=True)
    write(tables / "summary.csv", list(summary.values()))
    write(tables / "estimates.csv", estimates(runs, summary, seeds, switch))
    plot(runs, seeds, images, settings["baseline"], switch)


if __name__ == "__main__":
    main()
