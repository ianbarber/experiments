"""Plot paired accuracy changes at the 10% dose."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "results/followup/summary.json").read_text())["benchmarks"]
fig, ax = plt.subplots(figsize=(8.3, 4.1), layout="constrained")
groups = [("aligned10", "All matched tokens", "#216d8a"),
          ("shuffle10", "Shuffled directions", "#7b7188"),
          ("format10", "Ten format tokens", "#d47526"),
          ("content10", "Other tokens only", "#536953")]
for i, (key, label, color) in enumerate(groups):
    rows = [stats[key] for stats in data.values()]
    y = np.array([row["gain"] for row in rows]) * 100
    lo, hi = (np.array([row["ci95"] for row in rows]) * 100).T
    ax.errorbar(np.arange(3) + (i-1.5)*0.13, y, yerr=[y-lo, hi-y], fmt="o",
                capsize=3, color=color, label=label)
ax.axhline(0, lw=1, color="0.5")
ax.set_xticks(range(3), ["ARC-Challenge\n1,172 questions", "ARC-Easy\n2,376 questions", "CommonsenseQA\n1,221 questions"])
ax.set_ylabel("Accuracy change from native LFM (points)")
ax.set_title("Editing ten format tokens reproduced the multiple-choice gains", loc="left")
ax.legend(ncol=2, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(root / "images/format.png", dpi=160)
