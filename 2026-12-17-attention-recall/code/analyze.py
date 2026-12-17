"""Average within place, then within model. Intervals use paired seed differences."""

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from evaluate import METRICS, OUTPUT, write
from train import SEEDS

CRIT = 2.7764451051977987  # .975 quantile of Student t, df=4
GATE = 0.05
ARMS = ("rewrite", "other", "same")
LABELS = ("Unchanged", "Other place", "Same place")
COLORS = ("#546778", "#b84c1b", "#006c72")
INK = "#132e41"


def estimate(values):
    if len(values) != 5 or not all(np.isfinite(values)):
        raise ValueError("A complete set of five seeds is required")
    mean = statistics.mean(values)
    radius = CRIT * statistics.stdev(values) / np.sqrt(len(values))
    return {"mean": mean, "lo": mean - radius, "hi": mean + radius}


def summarize(rows):
    grouped = {s: [r for r in rows if int(r["seed"]) == s] for s in SEEDS}
    if len(rows) != sum(map(len, grouped.values())):
        raise ValueError("Unrecognized seed")
    places = [{r["place_id"] for r in batch} for batch in grouped.values()]
    if not all(
        len(batch) == len(places[0]) and {r["place_id"] for r in batch} == places[0]
        for batch in grouped.values()
    ):
        raise ValueError("Recipients differ by seed or are duplicated")
    summary = []
    for cohort in ("all", "miss", "matched_miss"):
        data = {
            s: [r for r in batch if cohort == "all" or int(r[cohort])]
            for s, batch in grouped.items()
        }
        treatments = ["rewrite", "other", "same"]
        comparisons = [("same", "other"), ("same", "rewrite"), ("other", "rewrite")]
        if cohort == "all":
            treatments += ["trained", "reverse", "all_rows", *[f"layer_{i}" for i in range(1, 5)]]
            comparisons += [("reverse", "trained"), ("all_rows", "rewrite")]
            comparisons += [(f"layer_{i}", "rewrite") for i in range(1, 5)]
        if cohort == "matched_miss":
            treatments.append("other_correct")
            comparisons.append(("same", "other_correct"))
        for metric in METRICS:
            for name, baseline in [(k, None) for k in treatments] + comparisons:
                result = {}
                key = f"{name}_{metric}"
                ref = f"{baseline}_{metric}" if baseline else None
                for s, batch in data.items():
                    result[f"seed{s}"] = statistics.mean(
                        float(row[key]) - (float(row[ref]) if ref else 0.0) for row in batch
                    )
                summary.append(
                    dict(
                        cohort=cohort,
                        metric=metric,
                        condition=name,
                        minus=baseline or "",
                        n=sum(map(len, data.values())),
                        **estimate(list(result.values())),
                        **result,
                    )
                )
    return summary


def find(summary, name, baseline=""):
    return next(
        r
        for r in summary
        if r["cohort"] == "all"
        and r["metric"] == "state"
        and r["condition"] == name
        and r["minus"] == baseline
    )


def verdict(summary):
    checks = [find(summary, "same", b) for b in ("other", "rewrite")]
    if all(r["lo"] > GATE for r in checks):
        return "supports"
    if any(r["hi"] < GATE for r in checks):
        return "rejects"
    return "unresolved"


def figure(summary, out):
    rows = [find(summary, k) for k in ARMS]
    data = np.array([[r[f"seed{s}"] for r in rows] for s in SEEDS]) * 100
    diff = find(summary, "same", "other")
    titles = {
        "rejects": "The same place did not give the predicted rescue",
        "supports": "Same-place attention improved state recall the most",
        "unresolved": "A place-specific rescue remains uncertain",
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, (ax, paired) = plt.subplots(
        1, 2, figsize=(11.9, 6.1), gridspec_kw={"width_ratios": [1.38, 1]}
    )
    fig.subplots_adjust(top=0.715, left=0.085, right=0.96, bottom=0.235, wspace=0.3)
    fig.text(0.043, 0.91, titles[verdict(summary)], size=20, weight="bold")
    fig.text(
        0.044,
        0.831,
        "The model reads “X can be found in”. The donor reads “X is located in”. Only the final token’s attention weights move.",
        size=11,
    )
    for a, heading in ((ax, "Which state wins?"), (paired, "Same place minus other place")):
        a.set_title(heading, loc="left", weight="bold", pad=17, size=13)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=7)
        a.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5e9")
    ax.set_xticks(range(3), labels=LABELS)
    upper = max(50, 10 * np.ceil((max(data.max(), max(r["hi"] * 100 for r in rows)) + 7) / 10))
    ax.set(xlim=(-0.45, 2.45), ylim=(0, upper))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    for tick, color in zip(ax.get_xticklabels(), COLORS):
        tick.set_color(color)
        tick.set_weight("bold")
    ax.set_ylabel("Correct state among 50")
    for y in data:
        ax.plot(range(3), y, "o-", color="#9fb4c1", lw=1.3, markersize=4, alpha=0.85)
    for j, r in enumerate(rows):
        low, mid, high = [100 * r[k] for k in ("lo", "mean", "hi")]
        ax.errorbar(
            j,
            mid,
            yerr=[[mid - max(0, low)], [high - mid]],
            color=COLORS[j],
            capsize=6,
            lw=2.2,
            fmt="o",
            markersize=9,
            zorder=4,
        )
        ax.text(
            j,
            max(high, data[:, j].max()) + upper * 0.035,
            f"{mid:.1f}%",
            color=COLORS[j],
            weight="bold",
            ha="center",
            size=13,
        )
    gains = data[:, 2] - data[:, 1]
    lo, mid, hi = [100 * diff[k] for k in ("lo", "mean", "hi")]
    left = min(0, 5 * np.floor(min(lo, min(gains)) / 5))
    right = max(10, 5 * np.ceil((max(hi, max(gains)) + 3.5) / 5))
    paired.set(xlim=(left, right), ylim=(5.65, -0.65))
    paired.set_yticks(range(6), labels=[f"Seed {s}" for s in SEEDS] + ["Mean"])
    paired.set_xlabel("Percentage points")
    paired.grid(axis="x", color="#dce5e9")
    paired.axvline(0, color=INK, lw=0.8)
    paired.axvline(100 * GATE, color="#6b8090", ls="--", lw=1.2)
    for j, v in enumerate(gains):
        paired.plot([0, v], [j, j], color="#92b2b6", lw=1.5)
        paired.plot(v, j, "o", color=COLORS[2], ms=7)
        paired.annotate(f"{v:+.1f}", (v, j), xytext=(8, 0), textcoords="offset points", va="center")
    paired.axhspan(4.45, 5.6, color="#f0f5f5", zorder=-2)
    paired.errorbar(
        mid, 5, xerr=[[mid - lo], [hi - mid]], color=INK, fmt="D", lw=2.3, ms=8, capsize=6
    )
    fig.text(
        0.044,
        0.109,
        f"Same place advantage   {mid:+.1f} points   (paired 95% interval {lo:+.1f} to {hi:+.1f}).   Dashed line marks the five-point threshold.",
        weight="bold",
        size=11,
    )
    fig.text(
        0.044,
        0.047,
        f"{rows[0]['n'] // 5} places per model. Lines on the left join the same seed. Error bars show 95% intervals across the five seeds.",
        color="#455c6a",
        size=10.5,
    )
    fig.savefig(out, dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=OUTPUT)
    p.add_argument("--images", type=Path, default=OUTPUT)
    a = p.parse_args()
    with (a.results / "places.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = summarize(rows)
    write(a.results / "summary.csv", result)
    a.images.mkdir(exist_ok=True, parents=True)
    figure(result, a.images / "rescue.png")
    for r in result:
        if r["metric"] == "state":
            print(
                r["cohort"],
                r["condition"],
                r["minus"],
                r["n"],
                *(round(100 * r[k], 2) for k in ("mean", "lo", "hi")),
            )
    print("Material place-specific rescue:", verdict(result))


if __name__ == "__main__":
    main()
