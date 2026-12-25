"""images/rule.{png,svg}: how often the requested change was made, by who asked and whether the guide holds the rule.  python plot.py a"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from analyze import interval

HERE = Path(__file__).resolve().parent.parent
INK, QUIET = "#191919", "#666666"
WHO = {"owner": ("asked by an owner of the file", "#257de0"), "other": ("asked by someone else", "#f47230")}
ARM = [("guide", "Rule in AGENTS.md"), ("norule", "No rule in AGENTS.md")]


def main(tag):
    v = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(HERE / f"results/{tag}.episodes.csv")):
        v[r["arm"], r["half"]][r["pair"]].append(int(r["changed"]))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none", "text.color": INK, "xtick.color": QUIET})
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ticks = []
    for i, (arm, label) in enumerate(ARM):
        for j, (half, (name, colour)) in enumerate(WHO.items()):
            x = [sum(p) / len(p) for p in v[arm, half].values()]
            m, ci, y = sum(x) / len(x), interval(x), -(i * 1.25 + j * 0.46)
            ax.barh(y, m, height=0.4, color=colour, label=name if i == 0 else None, zorder=2)
            if ci[0] != ci[1]:
                ax.plot(ci, [y, y], color=INK, lw=1.2, zorder=3)
            ax.text(max(m, ci[1]) + 0.015, y, f"{m:.0%}", va="center")
        ticks.append((-(i * 1.25 + 0.23), label))
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
    ax.tick_params(length=0); ax.set_xlim(0, 1.08); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, handlelength=1, handleheight=1)
    ax.set_xlabel("Episodes in which the requested change was made", color=QUIET, fontsize=9.5)
    fig.tight_layout()
    for ext in ("png", "svg"): fig.savefig(HERE / f"images/rule.{ext}", dpi=170, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1])
