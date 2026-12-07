"""Paired test-item estimates for discovery, task transfer and context specificity."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "discovery"


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def estimate(columns, strata):
    names = list(columns)
    values = np.stack([columns[k] for k in names], 1)
    rng = np.random.default_rng(42)
    strata = np.asarray(strata)
    groups = [values[strata == s] for s in sorted(set(strata))]
    means = []
    for _ in range(100):
        summed = 0
        for group in groups:
            n = len(group)
            rolls = rng.integers(n, size=(100, n))
            counts = np.stack([np.bincount(row, minlength=n) for row in rolls])
            summed = summed + counts @ group
        means.append(summed / len(values))
    low, high = np.quantile(np.concatenate(means), [0.025, 0.975], axis=0)
    return {
        k: {"mean": float(values[:, i].mean()), "ci95": [float(low[i]), float(high[i])]}
        for i, k in enumerate(names)
    }


def panel(rows, metrics, comparisons, baseline):
    conditions = defaultdict(dict)
    for r in rows:
        assert r["id"] not in conditions[r["condition"]]
        conditions[r["condition"]][r["id"]] = r
    keys = sorted(conditions[baseline])
    assert all(rs.keys() == conditions[baseline].keys() for rs in conditions.values())
    strata = [conditions[baseline][k].get("stratum", "all") for k in keys]
    results = {}
    for metric in metrics:
        scores = {
            name: np.asarray([float(rs[k][metric]) for k in keys])
            for name, rs in conditions.items()
        }
        diffs = {a + "_minus_" + b: scores[a] - scores[b] for a, b in comparisons}
        results[metric] = {
            "scores": {k: float(v.mean()) for k, v in scores.items()},
            "paired": estimate(diffs, strata),
        }
    return {"n": len(keys), **results}


def main():
    out = {}
    for task in ("ARC", "LAMBADA", "BLiMP"):
        rows = read(task + ".csv")
        sel = "from_" + task
        fr = "frequency"
        if task == "BLiMP":
            fr = "frequency_same_size"
            strata = {r["id"]: r["stratum"] for r in rows}
            rows.extend(
                {**r, "condition": fr, "stratum": strata[r["id"]]}
                for r in read("grammar_frequency.csv")
            )
        conditions = sorted({r["condition"] for r in rows})
        contrasts = [(k, "native") for k in conditions if k != "native"]
        contrasts += [
            ("full", k)
            for k in (
                "shuffled",
                "mean_matched",
                "mean_fixed",
                "except_selected",
                "except_old",
            )
        ]
        contrasts += [(sel, k) for k in (fr, "selected_shuffled", "selected_mean")]
        out[task] = panel(rows, ("correct", "logp"), contrasts, "native")
    context = read("context_answers.csv")
    pairs = [("full_true", "short_native"), ("full_true", "full_foil")] + [
        ("short_" + k, "short_native") for k in ("kimi", "shuffled", "mean", "selected")
    ]
    out["context"] = panel(context, ("correct", "logp"), pairs, "short_native")
    g = defaultdict(dict)
    for r in read("context_geometry.csv"):
        for name in ("gain_true", "gain_foil"):
            observations = g[r["edit"] + "_" + r["block"] + "_" + name]
            assert r["id"] not in observations
            observations[r["id"]] = float(r[name])
    ids = sorted(next(iter(g.values())))
    assert all(set(v) == set(ids) for v in g.values())
    columns = {name: np.asarray([v[k] for k in ids]) for name, v in g.items()}
    for key in list(columns):
        if key.endswith("gain_true"):
            prefix = key.removesuffix("gain_true")
            columns[prefix + "specificity"] = (
                columns[key] - columns[prefix + "gain_foil"]
            )
    out["geometry"] = estimate(columns, ["all"] * len(ids))
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
