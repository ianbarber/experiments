"""Subject-clustered, relation-stratified paired rescue estimates."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "rescue27"
CONDITIONS = (
    "fitted",
    "random",
    "global_shuffle",
    "relation_shuffle",
    "training_mean",
    "relation_mean",
    "same_answer",
    "different_answer",
    "three_shot_state",
    "small_fitted",
)
MAIN_CONTROLS = CONDITIONS[:8]


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def bootstrap(rows, values, seed=42):
    """Sum each subject's whole contribution and resample within its relation signature."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group"]].append(i)
    strata = defaultdict(list)
    for ix in groups.values():
        sig = tuple(sorted({rows[i]["rel"] for i in ix}))
        strata[sig].append(values[ix].sum(0))
    rng = np.random.default_rng(seed)
    total = np.zeros((10000, values.shape[1]), np.float64)
    for sig in sorted(strata):
        matrix = np.array(strata[sig])
        ng = len(matrix)
        if ng == 1:
            total += matrix
            continue
        for start in range(0, len(total), 100):
            counts = rng.multinomial(ng, np.full(ng, 1 / ng), size=100)
            total[start : start + 100] += counts @ matrix
    return total


def panel(rows, name, conditions=CONDITIONS):
    if not rows:
        return []

    def outcomes(r, k):
        if r[k] == "":
            return (0, 0, 0)
        hit = int(r[k])
        return 1, hit, int(r["fitted"]) - hit

    values = np.array([[outcomes(r, k) for k in conditions] for r in rows], np.int32)
    sums = values.sum(0)
    boot = bootstrap(rows, values.reshape(len(rows), -1)).reshape(
        10000, len(conditions), 3
    )
    result = []
    for j, k in enumerate(conditions):
        n, h, delta = sums[j].tolist()
        if not n:
            continue
        b = boot[:, j, :]
        b = b[b[:, 0] > 0]
        interval = np.quantile(100 * b[:, 1:] / b[:, [0]], [0.025, 0.975], axis=0)
        result.append(
            {
                "subset": name,
                "condition": k,
                "n": n,
                "hits": h,
                "rate": 100 * h / n,
                "rate_lo": interval[0, 0],
                "rate_hi": interval[1, 0],
                "fitted_minus": 100 * delta / n,
                "diff_lo": interval[0, 1],
                "diff_hi": interval[1, 1],
                "fit_only": sum(
                    r[k] != "" and r[k] == "0" and r["fitted"] == "1" for r in rows
                ),
                "control_only": sum(
                    r[k] != "" and r[k] == "1" and r["fitted"] == "0" for r in rows
                ),
            }
        )
    return result


def main():
    checks = {r["case"]: r for r in read("checks.csv")}
    rows = [{**r, **checks[r["case"]]} for r in read("conditions.csv")]
    assert len(rows) == len(checks) == len({r["case"] for r in rows})
    for r in rows:
        assert int(r["dark"]) == any(
            int(r[x]) for x in ("three_shot", "paraphrase", "rank_first")
        )
        assert bool(r["three_shot_state"] != "") == bool(int(r["dark"]))
        assert all(
            r[k] != ""
            for k in (
                "fitted",
                "random",
                "global_shuffle",
                "relation_shuffle",
                "training_mean",
            )
        )
    result = []
    counts = {}
    for tag, base in [
        ("all", rows),
        ("test", [r for r in rows if r["split"] == "test"]),
    ]:
        counts[tag] = {
            "eligible": len(base),
            "groups": len({r["group"] for r in base}),
            "multirelation_groups": sum(
                len(v) > 1 for v in relation_sets(base).values()
            ),
            "check_passes": {
                k: sum(int(r[k]) for r in base)
                for k in ("three_shot", "paraphrase", "rank_first")
            },
            "check_patterns": dict(
                Counter(
                    "".join(r[k] for k in ("three_shot", "paraphrase", "rank_first"))
                    for r in base
                )
            ),
            "candidate_count_range": [
                min(int(r["candidate_count"]) for r in base),
                max(int(r["candidate_count"]) for r in base),
            ],
        }
        parts = {
            "dark": [r for r in base if r["dark"] == "1"],
            "absent": [r for r in base if r["dark"] == "0"],
            "three_shot_pass": [r for r in base if r["three_shot"] == "1"],
            "exclusively_three_shot": [
                r
                for r in base
                if (r["three_shot"], r["paraphrase"], r["rank_first"])
                == ("1", "0", "0")
            ],
            "both_donors": [r for r in base if r["small_fitted"] != ""],
        }
        for key in ("dark", "absent"):
            parts["common_support_" + key] = [
                r for r in parts[key] if all(r[k] != "" for k in MAIN_CONTROLS)
            ]
        counts[tag]["strata"] = {k: len(v) for k, v in parts.items()}
        for k, rr in parts.items():
            result.extend(panel(rr, tag + "_" + k))
    save_csv("estimates.csv", result)
    (OUT / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    desc = []
    for column in ("rel", "answer_seen", "modal"):
        for val in sorted({r[column] for r in rows}):
            for name in ("dark", "absent"):
                rr = [
                    r
                    for r in rows
                    if r[column] == val and int(r["dark"]) == (name == "dark")
                ]
                for k in CONDITIONS:
                    paired = [r for r in rr if r[k] != ""]
                    if not paired:
                        continue
                    h = sum(int(r[k]) for r in paired)
                    net = sum(int(r["fitted"]) - int(r[k]) for r in paired)
                    desc.append(
                        {
                            "variable": column,
                            "value": val,
                            "stratum": name,
                            "condition": k,
                            "n": len(paired),
                            "hits": h,
                            "rate": 100 * h / len(paired),
                            "fitted_minus": 100 * net / len(paired),
                        }
                    )
    save_csv("breakdowns.csv", desc)
    # Across-stratum contrast retains subject dependence when a subject has both kinds of fact.
    out = []
    for k in ("relation_shuffle", "global_shuffle"):
        v = np.array(
            [
                [
                    int(r["dark"] == s) * val
                    for s in ("1", "0")
                    for val in (1, int(r["fitted"]) - int(r[k]))
                ]
                for r in rows
            ]
        )
        b = bootstrap(rows, v)

        def effect(a):
            return 100 * (a[..., 1] / a[..., 0] - a[..., 3] / a[..., 2])

        lo, hi = np.quantile(effect(b), [0.025, 0.975])
        out.append(
            {"control": k, "dark_minus_absent": effect(v.sum(0)), "lo": lo, "hi": hi}
        )
    save_csv("stratum_difference.csv", out)
    # Post-outcome diagnostics. Keep original strata and treatment outcomes intact.
    sources = {r["case"]: r for r in read("screen.csv")}
    by_source = defaultdict(list)
    for r in rows:
        if r["same_answer_case"] == "":
            continue
        alt = sources[r["same_answer_case"]]
        seen = alt["landmark_subject"] == "1" or alt["validation_subject"] == "1"
        status = "design_seen" if seen else "design_unseen"
        recall = "recalled" if alt["recipient_hit"] == "1" else "missed"
        stratum = "dark" if r["dark"] == "1" else "absent"
        by_source[stratum + "_" + status + "_" + recall].append(r)
    src = []
    for k, rs in sorted(by_source.items()):
        src.extend(panel(rs, k, ("fitted", "same_answer")))
    save_csv("alternate_source.csv", src)
    matched = []
    for label in ("dark", "absent"):
        pairs = []
        for r in rows:
            if (
                (r["dark"] == "1") != (label == "dark")
                or not r["same_answer_case"]
                or not r["different_answer_case"]
            ):
                continue
            peers = [
                sources[r[k + "_case"]] for k in ("same_answer", "different_answer")
            ]
            if all(
                v["recipient_hit"]
                == v["landmark_subject"]
                == v["validation_subject"]
                == "0"
                and v["recipient_span"] == "1"
                for v in peers
            ):
                pairs.append(r)
        matched.extend(
            panel(pairs, label, ("fitted", "same_answer", "different_answer"))
        )
        other = [{**r, "fitted": r["same_answer"]} for r in pairs]
        for r in panel(other, label, ("different_answer",)):
            matched.append(
                {**r, "condition": "different_answer_relative_to_same_answer"}
            )
    save_csv("matched_alternates.csv", matched)

    replay = {r["case"]: r for r in read("rank_replay.csv")}
    assert set(replay) == set(checks)
    alt_results = []
    for label in ("dark", "absent"):
        alt_rows = [
            r
            for r in rows
            if (
                r["three_shot"] == "1"
                or r["paraphrase"] == "1"
                or replay[r["case"]]["rank"] == "1"
            )
            == (label == "dark")
        ]
        alt_results.extend(
            panel(alt_rows, label, ("fitted", "relation_shuffle", "global_shuffle"))
        )
    save_csv("rank_sensitivity.csv", alt_results)


def relation_sets(rows):
    rels = defaultdict(set)
    for r in rows:
        rels[r["group"]].add(r["rel"])
    return rels


if __name__ == "__main__":
    main()
