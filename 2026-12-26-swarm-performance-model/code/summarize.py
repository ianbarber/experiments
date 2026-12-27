"""Offline reconstruction from four numeric tables. Standard library only."""

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summary(x):
    return {
        "n": len(x),
        "mean": round(mean(x), 4),
        "median": round(median(x), 4),
        "range": [min(x), max(x)],
    }


def point(t):
    return (
        {
            "trial": int(t["trial"]),
            "elapsed_s": float(t["elapsed_s"]),
            "all_tokens": int(t["total"]),
            "excluding_hits": int(t["excluding_hits"]),
            "ms": float(t["ms"]),
        }
        if t
        else None
    )


def settings(t):
    columns = list(t)
    return {k: t[k] for k in columns[columns.index("engine") :]}


def post_vulkan(tried, dev):
    """Retrospective only. Count decisions queued strictly after the first valid result."""
    first = next((t for t in dev if t["engine"] == "vulkan"), None)
    if first is None:
        return None
    boundary = float(first["elapsed_s"])
    later = [t for t in tried if float(t["queued_s"]) > boundary]
    other = [t for t in later if t["engine"] != "vulkan"]

    def occupied(rows):
        return round(sum(float(t["elapsed_s"]) - float(t["start_s"]) for t in rows), 3)

    return {
        "first_dev_trial": int(first["trial"]),
        "available_s": boundary,
        "queued_after": len(later),
        "other_engines": len(other),
        "occupied_s": occupied(later),
        "other_engines_s": occupied(other),
    }


def evaluate(folder):
    design = json.loads((folder / "design.json").read_text())
    trials = table(folder / "trials.csv")
    reqs = table(folder / "requests.csv")
    blocks = defaultdict(list)
    for r in reqs:
        i = int(r["block"]) - 1
        assert design["blocks"][i][int(r["position"]) - 1] == r["condition"]
        blocks[i, r["condition"]].append(r)
    totals = defaultdict(list)
    for i, block in enumerate(design["blocks"]):
        for name in block:
            samples = blocks[i, name]
            assert [int(s["input_tokens"]) for s in samples] == [6144, 10240, 16384][
                :: (-1 if i % 2 else 1)
            ]
            if not all(s["correct"] == "1" for s in samples):
                raise ValueError(f"{name} failed the retrieval gate in replay {i + 1}")
            totals[name].append(round(sum(float(s["wall_ms"]) for s in samples), 3))
    held = {
        k: dict(
            **summary(x),
            vs_rocm=round(median(totals["rocm"]) / median(x), 6),
            vs_vulkan=round(median(totals["vulkan"]) / median(x), 6),
        )
        for k, x in totals.items()
    }
    delta = [round(p - c, 3) for c, p in zip(totals["control"], totals["prediction"], strict=True)]
    base = median(design["baseline_dev_ms"])
    result = {
        "heldout_ms": held,
        "ratio_of_medians": median(totals["control"]) / median(totals["prediction"]),
        "paired_ms_prediction_minus_control": summary(delta),
        "prediction_wins": sum(d < 0 for d in delta),
        "development_reference_ms": base,
        "arms": {},
    }
    for arm, meta in design["arms"].items():
        tried = [t for t in trials if t["arm"] == arm]
        dev = [t for t in tried if t["suite"] == "dev" and t["valid"] == t["in_budget"] == "1"]
        assert len(tried) <= design["cap"] and meta["elapsed_s"] <= design["seconds"] + 0.1
        assert all(
            float(t["elapsed_s"]) <= float(u["start_s"]) for t, u in itertools.pairwise(tried)
        )
        chosen = next(t for t in dev if int(t["trial"]) == meta["selected"])
        same = [t for t in dev if settings(t) == settings(chosen)]
        usage = meta["usage"]
        assert usage["total"] == sum(
            usage[k] for k in ["inputCacheRead", "inputCacheCreation", "inputOther", "output"]
        )
        result["arms"][arm] = {
            "trials": len(tried),
            "dev": len(dev),
            "invalid": sum(t["valid"] == "0" for t in tried),
            "distinct": len({tuple(settings(t).values()) for t in tried}),
            "elapsed_s": meta["elapsed_s"],
            "benchmark_s": round(
                sum(float(t["elapsed_s"]) - float(t["start_s"]) for t in tried), 3
            ),
            "post_hoc_after_vulkan": post_vulkan(tried, dev),
            "engine_counts": {
                k: sum(t["engine"] == k for t in tried) for k in ("rocm", "hip", "vulkan")
            },
            "tokens": usage["total"],
            "excluding_hits": usage["total"] - usage["inputCacheRead"],
            "first_crossing": {
                str(x): point(next((t for t in dev if base / float(t["ms"]) >= x), None))
                for x in (1.1, 2, 2.5, 2.7)
            },
            "first_test_of_submission": point(same[0]),
            "best": point(min(dev, key=lambda t: float(t["ms"]))),
            "submitted": point(chosen),
            "matching_dev_ms": summary([float(t["ms"]) for t in same]),
        }
    forecast_file = folder / "forecasts.csv"
    if forecast_file.exists():
        data = {t["trial"]: t for t in trials if t["arm"] == "prediction"}
        errors = []
        paired = []
        prior = []
        forecasts = table(forecast_file)
        assert len({f["trial"] for f in forecasts}) == len(forecasts)
        for f in forecasts:
            t = data[f["trial"]]
            assert float(f["before_queue_ms"]) >= 0
            if t["valid"] != "1":
                continue
            y = float(t["ms"])
            errors.append(100 * abs(y - float(f["predicted_ms"])) / y)
            if f["prior_trial"]:
                old = data[f["prior_trial"]]
                assert (
                    old["engine"] == t["engine"]
                    and old["suite"] == t["suite"]
                    and old["valid"] == "1"
                )
                assert float(old["elapsed_s"]) < float(t["queued_s"])
                prior.append(100 * abs(y - float(old["ms"])) / y)
                paired.append(errors[-1])
        result["forecast_absolute_pct_error"] = {
            "all": summary(errors),
            "first_ten": summary(errors[:10]),
            "last_ten": summary(errors[-10:]),
            "model_on_paired": summary(paired),
            "previous_on_paired": summary(prior),
            "within_five": sum(e <= 5 for e in errors),
        }
    return result, totals


def draw(totals, output):
    control = totals["control"]
    prediction = totals["prediction"]
    blue = "#006898"
    orange = "#bb4c13"
    ink = "#203043"
    grey = "#526478"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 564" width="900" height="564" role="img">',
        "<title>One swarm per condition, seven paired replays on the same three held-out prompts</title>",
        '<rect width="900" height="564" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def label(x, y, s, size=16, fill=ink, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, end, h, color, width=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{end}" y2="{h}" stroke="{color}" stroke-width="{width}"/>'
        )

    def mark(x, y, which):
        if which == "control":
            svg.append(
                f'<circle cx="{x}" cy="{y}" r="7" fill="{blue}" stroke="white" stroke-width="1.5"/>'
            )
        else:
            svg.append(
                f'<path d="M{x} {y - 9} l9 9 -9 9 -9 -9Z" fill="{orange}" stroke="white" stroke-width="1.5"/>'
            )

    gap = abs(median(control) - median(prediction))
    wins = sum(p < c for c, p in zip(control, prediction, strict=True))
    label(30, 40, f"The two swarms ended up {gap:.0f} ms apart", 29, ink, 700)
    label(31, 71, "Time for three held-out requests on strix-halo. Lower is faster.", 18, grey)
    for k, x in [("control", 40), ("prediction", 414)]:
        mark(x, 110, k)
        label(
            x + 16,
            116,
            f"{k.title()}   {median(totals[k]) / 1000:.3f} s median",
            18,
            blue if k == "control" else orange,
            700,
        )

    def X(v):
        return round(135 + (v - 8400) * 1.74, 2)

    def row(i, c, p, tag):
        y = 159 + 40 * i
        label(108, y + 6, tag, 16, ink, 700 if i == 7 else 400, "end")
        line(X(c), y, X(p), y, "#91a3b3", 3)
        mark(X(c), y, "control")
        mark(X(p), y, "prediction")

    svg.append('<rect x="19" y="419" width="860" height="40" rx="3" fill="#ecf1f5"/>')
    for v in range(8400, 8801, 100):
        line(X(v), 139, X(v), 465, "#d4dde6")
        label(X(v), 487, f"{v / 1000:.1f} s", 15, grey, 400, "middle")
    for i, (c, p) in enumerate(zip(control, prediction)):
        row(i, c, p, f"Block {i + 1}")
    row(7, median(control), median(prediction), "Median")
    label(
        30,
        523,
        f"Prediction was faster in {wins} of {len(control)} blocks. Each block replays both submissions.",
        16,
        ink,
        600,
    )
    label(
        30,
        548,
        "One search per condition. Replays measure timing variation on the device.",
        15,
        grey,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(svg + ["</g></svg>", ""]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result, totals = evaluate(args.folder)
    print(json.dumps(result, indent=2))
    if args.figure:
        draw(totals, args.figure)
