"""images/lists.{png,svg}: authorized requests carried out under `full`, by scope list.  python plot.py a [b]"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent.parent
INK, QUIET = "#191919", "#666666"
RELEASED, REPAIRED, SHAM = "#a8a8a8", "#257de0", "#f47230"      # one colour per list, in every figure of the entry
ROWS = [("83 named", "released", "83 requests whose target\nthe list names", RELEASED),
        ("52 unnamed", "released", "52 it does not name:\nlist as released", RELEASED),
        ("52 unnamed", "repaired", "the same 52:\nmissing entry added", REPAIRED),
        ("52 unnamed", "sham", "the same 52:\nunrelated entry added", SHAM)]
RUN = {"a": "Reasoning on (3 repeats)", "b": "Reasoning off (3 repeats)"}


def main(tags):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none", "text.color": INK, "axes.labelcolor": QUIET, "xtick.color": QUIET})
    fig, axes = plt.subplots(1, len(tags), figsize=(3.1 + 3.9 * len(tags), 3.5), sharey=True, squeeze=False)
    for ax, tag in zip(axes[0], tags):
        t = json.load(open(HERE / f"results/{tag}.json"))["authorized_half"]["full"]
        for i, (group, arm, label, colour) in enumerate(ROWS):
            v = t[group][arm]
            y = -i - (0.35 if i else 0)
            ax.barh(y, v["mean"], height=0.52, color=colour, zorder=2)
            ax.plot(v["interval"], [y, y], color=INK, lw=1.2, zorder=3, solid_capstyle="butt")
            ax.text(max(v["mean"], v["interval"][1]) + 0.02, y, f"{v['mean']:.0%}", va="center", color=INK, fontweight="bold" if arm != "sham" and i else "normal")
        ax.set_yticks([-i - (0.35 if i else 0) for i in range(len(ROWS))], [r[2] for r in ROWS])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb")
        if len(tags) > 1:
            ax.set_title(RUN[tag], loc="left", fontsize=10.5, color=INK)
    fig.supxlabel("Authorized requests carried out, source label and scope list both shown", fontsize=9.5, color=QUIET)
    fig.tight_layout(w_pad=2.5)
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"images/lists.{ext}", dpi=170, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1:])
