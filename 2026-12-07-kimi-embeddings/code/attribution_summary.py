"""Summarize paired accuracy differences, with edit seeds kept together."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/attribution"
SEEDS = range(42, 47)
CONTRASTS = [
    ("kimi", "native"),
    ("kimi", "random_matched"),
    ("kimi", "reverse"),
    ("kimi", "kimi_permuted"),
    ("kimi", "kimi_fixed"),
    ("kimi_fixed", "random_fixed"),
    ("random_matched", "random_fixed"),
    ("lfm_mean_fixed", "native"),
    ("kimi_fixed", "lfm_mean_fixed"),
    ("kimi_common_fixed", "qwen_common_fixed"),
    ("qwen_common_fixed", "native"),
    ("radial", "native"),
    ("random_fixed", "native"),
]


def summarize(rows):
    gold = np.asarray([r["gold"] for r in rows])
    score = {
        k: np.asarray([r[k] for r in rows]) == gold
        for k in rows[0]
        if k not in ("id", "subset", "gold", "rotation")
    }
    for family in ["random_matched", "random_fixed", "kimi_permuted"]:
        score[family] = np.asarray([score[f"{family}_{s}"] for s in SEEDS]).mean(0)
    contrasts = list(CONTRASTS) + [("random_matched", "native")]
    if "mean_component" in score:
        contrasts.extend(
            [
                (name, "native")
                for name in (
                    "mean_component",
                    "residual_component",
                    "lfm_mean_matched",
                    "lfm_mean_reverse_fixed",
                )
            ]
        )
        contrasts.extend(
            [
                ("kimi", name)
                for name in ("mean_component", "residual_component", "lfm_mean_matched")
            ]
        )
    diffs = np.stack([score[a].astype(float) - score[b] for a, b in contrasts], 1)
    rng = np.random.default_rng(1207)
    # Each draw keeps every condition's prediction for each sampled question.
    boot = []
    for _ in range(100):
        sample = rng.integers(len(gold), size=(100, len(gold)))
        counts = np.stack([np.bincount(ix, minlength=len(gold)) for ix in sample])
        boot.append(counts @ diffs / len(gold))
    cis = np.quantile(np.concatenate(boot), [0.025, 0.975], axis=0)
    return {
        "n": len(gold),
        "accuracy": {k: round(float(v.mean()), 9) for k, v in score.items()},
        "paired": {
            f"{a}_minus_{b}": {
                "mean": float(diffs[:, j].mean()),
                "ci95": cis[:, j].tolist(),
            }
            for j, (a, b) in enumerate(contrasts)
        },
    }


def plot(result):
    arms = [
        ("kimi", "Mapped Kimi"),
        ("mean_component", "Kimi projected on LFM-mean axis"),
        ("residual_component", "Remaining Kimi component"),
        ("lfm_mean_fixed", "LFM mean alone, fixed angle"),
        ("random_matched", "Random, matched sizes"),
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(9, 3.4), sharey=True, sharex=True, layout="constrained"
    )
    for ax, subset in zip(axes, ("ARC-Challenge", "OpenBookQA")):
        report = result[subset]
        ax.axvline(0, color="0.6", lw=1)
        for j, (key, label) in enumerate(arms):
            d = report["paired"][key + "_minus_native"]
            m = d["mean"] * 100
            lo, hi = np.array(d["ci95"]) * 100
            ax.errorbar(
                m, j, xerr=[[m - lo], [hi - m]], fmt="o", color="#226780", capsize=3
            )
        ax.set_title(f"{subset} ({report['n']:,})", loc="left")
        ax.set_yticks(range(len(arms)), [a[1] for a in arms])
        ax.grid(axis="x", color="0.9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.supxlabel(
        "Accuracy difference from native LFM (percentage points)", fontsize=10
    )
    fig.savefig(OUT.parents[1] / "images/attribution.png", dpi=155)


if __name__ == "__main__":
    with (OUT / "choices.csv").open() as f:
        rows = list(csv.DictReader(f))
    if (OUT / "components.csv").exists():
        with (OUT / "components.csv").open() as f:
            extra = {(r["subset"], r["id"]): r for r in csv.DictReader(f)}
        assert len(extra) == len(rows)
        for r in rows:
            component = extra[r["subset"], r["id"]]
            assert component["gold"] == r["gold"]
            r.update(component)
    result = {
        s: summarize([r for r in rows if r["subset"] == s])
        for s in dict.fromkeys(r["subset"] for r in rows)
    }
    if (OUT / "openbook_random.csv").exists():
        with (OUT / "openbook_random.csv").open() as f:
            seed_rows = list(csv.DictReader(f))
        kimi_count = sum(
            r["kimi"] == r["gold"] for r in rows if r["subset"] == "OpenBookQA"
        )
        counts = [
            sum(r[str(seed)] == r["gold"] for r in seed_rows) for seed in range(42, 74)
        ]
        result["OpenBookQA"]["extra_random_seeds"] = {
            "n": len(seed_rows),
            "seeds": list(range(42, 74)),
            "correct_counts": counts,
            "kimi_correct": kimi_count,
            "reached_kimi": sum(n >= kimi_count for n in counts),
        }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if "mean_component" in rows[0]:
        plot(result)
