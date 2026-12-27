"""Three measured gains, retaining the sign of each workload's change."""

import math
import sys
from pathlib import Path

from summarize import ARMS, summary


def chart(data, out):
    values = [v for a in data["arms"].values() for v in a["gains"].values()]
    l, h = min([0] + values), max([0] + values)
    radius = max(5, 5 * math.ceil(max(abs(l), abs(h)) / 5))
    center = 512

    def x(v):
        return round(center + 254 * v / radius, 2)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="517" viewBox="0 0 960 517" role="img">',
        "<title>Additional latency reduction when an incoming agent receives team files</title>",
        '<rect width="960" height="517" fill="white"/><g font-family="DejaVu Sans,sans-serif">',
    ]
    ink = "#192c41"
    grey = "#536579"

    def label(col, y, text, sz=16, fill=ink, bold=400, anchor="start"):
        svg.append(
            f'<text x="{col}" y="{y}" fill="{fill}" font-size="{sz}" font-weight="{bold}" text-anchor="{anchor}">{text}</text>'
        )

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    def dot(x, y, tone, target):
        if target == "city":
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{tone}"/>')
        elif target == "batch":
            svg.append(
                f'<rect x="{x - 6}" y="{y - 6}" width="12" height="12" fill="white" stroke="{tone}" stroke-width="2.5"/>'
            )
        else:
            svg.append(
                f'<path d="M{x} {y - 10}l10 10 -10 10 -10 -10Z" fill="{tone}" stroke="white" stroke-width="1"/>'
            )

    def signed(v):
        return f"{v:+.1f}%" if abs(v) >= 0.05 else "0.0%"

    label(29, 42, "Did the team’s files help an incoming agent?", 28, ink, 700)
    label(
        30,
        73,
        "Latency change relative to a reader with the same trial table. Positive means faster with files.",
        16,
        grey,
    )
    for xpos, key, txt in [
        (40, "city", "Short-heavy"),
        (212, "batch", "Document-heavy"),
        (406, "gain", "Equal-weight average"),
    ]:
        dot(xpos, 109, ink, key)
        label(xpos + 17, 115, txt, 15)
    label(873, 155, "Average", 15, grey, 600, "middle")
    for value in [-radius, -radius / 2, 0, radius / 2, radius]:
        line(
            x(value),
            165,
            x(value),
            393,
            grey if value == 0 else "#d6e0e9",
            1.6 if value == 0 else 1,
        )
        label(x(value), 155, signed(value), 14, grey, 400, "middle")
    for idx, (k, title, color) in enumerate(
        zip(
            ARMS,
            ["Free coordination", "Journal", "Journal + forecasts"],
            ["#345984", "#047861", "#a64820"],
        )
    ):
        a = data["arms"][k]
        y = 202 + 76 * idx
        label(30, y + 6, title, 18, color, 600)
        line(x(a["gains"]["city"]), y - 15, x(a["gains"]["batch"]), y + 15, color, 1.6)
        dot(x(a["gains"]["city"]), y - 15, color, "city")
        dot(x(a["gains"]["batch"]), y + 15, color, "batch")
        dot(x(a["gain_pp"]), y, color, "gain")
        label(873, y + 7, signed(a["gain_pp"]), 21, color, 700, "middle")
    line(30, 402, 925, 402, "#c8d3de")
    label(
        30,
        440,
        f"Forecasts minus journal    {data['forecast_minus_journal_pp']:+.2f} percentage points",
        21,
        ink,
        700,
    )
    label(
        30,
        473,
        "One swarm and two fresh readers per condition. Each decision uses three hardware replays.",
        15,
        grey,
    )
    label(
        30,
        496,
        "Matched policy choices share their timings. The two workloads are connected within each team.",
        15,
        grey,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text("\n".join(svg + ["</g></svg>", ""]))


if __name__ == "__main__":
    chart(summary(Path(sys.argv[1])), Path(sys.argv[2]))
