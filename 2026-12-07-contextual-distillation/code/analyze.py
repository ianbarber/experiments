"""Pair every arm by article and item, treating the two training seeds as fixed."""

import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from data import ENTRY, RESULTS, save

SEEDS = (42, 43)
ARMS = ("answers", "aligned", "shuffled")


def intervals(values, groups):
    distinct, labels = np.unique(groups, return_inverse=True)
    sizes = np.bincount(labels)
    sums = np.bincount(labels, weights=values)
    ix = np.random.default_rng(42).integers(len(distinct), size=(10000, len(distinct)))
    return {
        "mean": float(np.mean(values)),
        "ci95": np.quantile(
            sums[ix].sum(1) / sizes[ix].sum(1), [0.025, 0.975]
        ).tolist(),
    }


def summarize(arrays, groups):
    estimates = {a: intervals(x, groups) for a, x in arrays.items()}
    diffs = {
        a + "_minus_" + b: intervals(arrays[a] - arrays[b], groups)
        for a, b in [
            ("answers", "native"),
            ("aligned", "answers"),
            ("aligned", "shuffled"),
            ("shuffled", "answers"),
        ]
    }
    return {
        "n": len(groups),
        "groups": len(set(groups)),
        "scores": estimates,
        "differences": diffs,
    }


def plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.65), layout="constrained")
    positions = np.arange(len(ARMS))
    for seed, color, marker in [(42, "#24718a", "o"), (43, "#99572c", "s")]:
        runs = [f"{arm}_{seed}" for arm in ARMS]
        geometry = [summary["geometry"][name] for name in runs]
        f1 = [100 * summary["by_run"][name]["original_f1"] for name in runs]
        for ax, values in zip(axes, (geometry, f1)):
            ax.plot(
                positions,
                values,
                marker=marker,
                color=color,
                label=f"Seed {seed}",
                lw=1.7,
            )
    for ax, title in zip(
        axes, ("State correlation with Qwen", "Free-response F1 (points)")
    ):
        ax.set_title(title, loc="left")
        ax.set_xticks(
            positions, ["Answers\nonly", "+ matched\nstates", "+ shuffled\nstates"]
        )
        ax.set_xlim(-0.15, 2.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e4e5", lw=0.6)
    axes[0].set_ylim(0.62, 0.75)
    axes[1].set_ylim(82, 88)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(ENTRY / "images/effects.png", dpi=165)


def main():
    read = lambda key: json.loads((RESULTS / (key + ".json")).read_text())
    ids = [r for r in read("selection") if r["split"] == "test"]
    groups = [r["article"] for r in ids]
    names = ["native"] + [f"{arm}_{seed}" for arm in ARMS for seed in SEEDS]
    data = {name: read(name) for name in names}
    numeric = read("numeric")
    summary = {
        "geometry": {name: res["geometry"] for name, res in data.items()},
        "tasks": {},
        "by_run": defaultdict(dict),
    }
    for task, fmt, col in [
        ("original_f1", "original", 1),
        ("original_em", "original", 0),
        ("alternate_f1", "alternate", 1),
        ("alternate_em", "alternate", 0),
        ("numeric", "", 0),
    ]:
        arrays = {}
        for name in names:
            arr = np.array(
                [v[name] for v in numeric.values()]
                if task == "numeric"
                else [data[name]["trials"][r["id"]][fmt][col] for r in ids]
            )
            summary["by_run"][name][task] = float(arr.mean())
            arrays[name] = arr
        paired = {"native": arrays["native"]}
        for arm in ARMS:
            paired[arm] = np.mean([arrays[f"{arm}_{seed}"] for seed in SEEDS], axis=0)
        summary["tasks"][task] = summarize(
            paired, list(numeric) if task == "numeric" else groups
        )
    t = {r["id"]: r for r in read("teacher_scores")}
    summary["teacher"] = {
        m: intervals(np.array([t[r["id"]][m] for r in ids]), groups)
        for m in ("f1", "em")
    }
    save(RESULTS / "summary.json", summary)
    plot(summary)


if __name__ == "__main__":
    main()
