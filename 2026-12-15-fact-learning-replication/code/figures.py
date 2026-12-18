"""One figure for later products and one for the fact-loss plateau."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

STYLES = {"uniform": ("Uniform", "#2156b8"), "warmup": ("Subset first", "#b84220")}
INK, MUTED = "#142d41", "#4a6271"


def plot(runs, seeds, images, baseline, switch):
    steps = runs["uniform", seeds[0]]["step"]
    marked = 4 * switch
    for field, name, title, subtitle in (
        (
            "rest_acc",
            "recall",
            "Recall on products outside the initial subset",
            f"Accuracy on held-out wording for products introduced after step {switch:,} in the subset-first run.",
        ),
        (
            "known_loss",
            "loss",
            "How long does fact loss stay near chance?",
            "Mean loss in nats on the correct answer token across the full catalog sample.",
        ),
    ):
        recall = field == "rest_acc"
        fig, ax = plt.subplots(figsize=(10, 5.3))
        fig.subplots_adjust(left=0.085, bottom=0.20, right=0.965, top=0.745)
        fig.text(0.035, 0.91, title, fontsize=20, weight="bold", color=INK)
        fig.text(0.037, 0.845, subtitle, fontsize=11.5, color=MUTED)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#d7e1e4", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, labelsize=10, pad=7)
        ax.set_xlim(0, steps[-1])
        ticks = [0, switch, 2 * switch, marked, 6 * switch, 8 * switch, steps[-1]]
        ticks = sorted({x for x in ticks if x <= steps[-1]})
        ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
        ax.axvline(switch, color=MUTED, lw=1.2, ls=(0, (2, 3)))
        if recall:
            ax.set_ylim(-0.01, 1.02)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_ylim(-0.1, max(7, np.ceil(max(data[field].max() for data in runs.values()))))
            ax.axhline(baseline, color=MUTED, lw=1.2, ls=(0, (4, 4)))
            ax.text(
                steps[-1] * 0.98,
                baseline + 0.2,
                f"Field only   {baseline:.2f} nats",
                ha="right",
                color=MUTED,
                fontsize=10,
            )
        for schedule, (label, color) in STYLES.items():
            scores = np.array([runs[schedule, seed][field] for seed in seeds])
            avg = scores.mean(0)
            ax.fill_between(steps, scores.min(0), scores.max(0), facecolor=color, alpha=0.13)
            ax.plot(steps, avg, color=color, lw=2.7, label=label, solid_capstyle="round")
            if recall and marked in steps:
                value = avg[steps == marked][0]
                ax.scatter(marked, value, s=75, edgecolor="white", color=color, zorder=4)
                offset = 18 if value < 0.5 else -24
                ax.annotate(
                    f"{value:.1%}",
                    (marked, value),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    weight="bold",
                    color=color,
                    fontsize=13,
                    bbox={"fc": "white", "ec": "none", "pad": 1},
                )
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower left",
            bbox_to_anchor=(0.027, 0.04),
            frameon=False,
            ncol=2,
            fontsize=11,
            labelcolor=INK,
            handlelength=1.8,
            columnspacing=1.2,
        )
        n = len(seeds)
        foot = f"Mean and range across {n} paired seeds" if n > 1 else f"Seed {seeds[0]}"
        fig.text(
            0.96,
            0.071,
            foot + "   ·   Dotted line marks expansion",
            ha="right",
            fontsize=10,
            color=MUTED,
        )
        ax.set_xlabel("Training step", labelpad=8, color=MUTED, fontsize=10)
        fig.savefig(images / f"{name}.png", dpi=155)
        plt.close(fig)
