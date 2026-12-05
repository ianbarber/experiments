"""Regenerate stratified paired intervals, coverage, and the headline figure."""

import csv
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from study import ENTRY, RESULTS, WORK, normalized, readrows, save
from transfer import overlap, training_ids

DIRECTIONS = [
    ("lfm_to_qwen", "LFM3 → Qwen3.5"),
    ("qwen_to_lfm", "Qwen3.5 → LFM3"),
    ("mamba_to_qwen", "Mamba → Qwen3.5"),
    ("qwen_to_mamba", "Qwen3.5 → Mamba"),
    ("large_to_lfm", "Qwen3.8 → LFM3"),
    ("llada_to_qwen", "LLaDA → Qwen3.5"),
]


def interval(rows, cols, subjects=None):
    rng = np.random.default_rng(42)
    vals = np.asarray([[r[c] for c in cols] for r in rows], dtype=np.int8)
    if subjects is not None:
        clusters = defaultdict(list)
        for i, subject in enumerate(subjects):
            clusters[subject].append(i)
        sums = np.array([vals[items].sum(axis=0) for items in clusters.values()])
        sizes = np.array([len(items) for items in clusters.values()])
        sample = rng.integers(len(sizes), size=(10000, len(sizes)))
        return vals, sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)[:, None]

    group = defaultdict(list)
    for i, r in enumerate(rows):
        group[r["rel"]].append(i)
    boot = np.zeros((10000, len(cols)))
    for indices in group.values():
        sample = rng.choice(indices, size=(10000, len(indices)), replace=True)
        boot += vals[sample].sum(1)
    boot /= len(rows)
    return vals, boot


def summarize():
    rows = readrows()
    coverage = {}
    for path in sorted(WORK.glob("native_*.json")):
        data = json.loads(path.read_text())
        byrel = defaultdict(lambda: [0, 0])
        for i, v in data.items():
            group = byrel[rows[int(i)]["rel"]]
            group[0] += 1
            group[1] += v["hit"]
        coverage[path.stem.removeprefix("native_")] = {
            "screened": len(data),
            "known": sum(v["hit"] for v in data.values()),
            "by_relation": byrel,
        }
    save(RESULTS / "coverage.json", coverage)
    summary = []
    relation = []
    label_overlap = []
    bycase = {r["case"]: r for r in rows}
    for path in sorted(RESULTS.glob("*_design.json")):
        tag = path.name.removesuffix("_design.json")
        design = json.loads(path.read_text())
        models = [design["donor"], design["recipient"]]
        if "_common_" in tag:
            models.extend(tag.split("_common_")[1].split("_"))
        landmarks = training_ids(rows, overlap(models))
        assert len(landmarks) == design["train"]
        train_answers = {normalized(rows[i]["answer"]) for i in landmarks}
        for seed in (42, 43):
            data = json.loads((RESULTS / f"{tag}_{seed}.json").read_text())
            novel = [
                r
                for r in data
                if normalized(bycase[r["donor"]]["answer"]) not in train_answers
            ]
            label_overlap.append(
                {
                    "direction": tag,
                    "seed": seed,
                    "trials": len(data),
                    "unseen": len(novel),
                    "unseen_fit": sum(r["fit"] for r in novel),
                    "unseen_shuffle": sum(r["shuffle"] for r in novel),
                }
            )
            cols = [k for k in data[0] if k not in ("donor", "recipient", "rel")]
            vals, boot = interval(data, cols)

            def write(condition, arr, boots, tag=tag, seed=seed):
                low, high = np.quantile(boots, [0.025, 0.975])
                summary.append(
                    {
                        "direction": tag,
                        "seed": seed,
                        "condition": condition,
                        "n": len(arr),
                        "count": int(arr.sum()),
                        "estimate": arr.mean(),
                        "lo95": low,
                        "hi95": high,
                    }
                )

            for k, c in enumerate(cols):
                write(c, vals[:, k], boot[:, k])
            for ref in ("shuffle", "tuned_shuffle", "self_swap"):
                i, j = cols.index("fit"), cols.index(ref)
                write(
                    f"fit_minus_{ref}", vals[:, i] - vals[:, j], boot[:, i] - boot[:, j]
                )
            for key in sorted({v["rel"] for v in data}):
                part = [v for v in data if v["rel"] == key]
                relation.append(
                    dict(
                        direction=tag,
                        seed=seed,
                        relation=key,
                        n=len(part),
                        **{
                            k: sum(z[k] for z in part)
                            for k in ("fit", "self_swap", "shuffle", "random")
                        },
                    )
                )
    for fname, obj in (
        ("estimates.csv", summary),
        ("relations.csv", relation),
        ("answer_overlap.csv", label_overlap),
    ):
        with (RESULTS / fname).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=obj[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(obj)
    plot(summary)


def plot(summary):
    points = {(x["direction"], x["condition"]): x for x in summary if x["seed"] == 42}
    directions = [(tag, label) for tag, label in DIRECTIONS if (tag, "fit") in points]
    fig, ax = plt.subplots(figsize=(9, 1.85 + 0.61 * len(directions)))
    y = np.arange(len(directions))
    names = []
    for tag, label in directions:
        if tag == "large_to_lfm":
            label += " (NF4 donor)"
        if tag == "llada_to_qwen":
            label += " (masked donor)"
        names.append(f"{label}   ·   N={points[tag, 'fit']['n']}")
    for name, label, color, delta in (
        ("shuffle", "Shuffled within relation", "#999999", 0.20),
        ("fit", "Fitted rotation", "#156a91", 0.0),
        ("self_swap", "Recipient self-swap", "#c16034", -0.20),
    ):
        rec = [points[tag, name] for tag, _ in directions]
        v = np.array([p["estimate"] for p in rec]) * 100
        low = np.array([p["lo95"] for p in rec]) * 100
        high = np.array([p["hi95"] for p in rec]) * 100
        ax.errorbar(
            v,
            y + delta,
            xerr=[v - low, high - v],
            fmt="o",
            color=color,
            ms=6,
            capsize=2,
            lw=1.4,
            label=label,
        )
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Swaps producing the donor’s answer (%)")
    ax.set_title(
        "Can one model read another model’s subject state?",
        loc="left",
        fontweight="bold",
        pad=35,
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncol=3,
        borderaxespad=0,
        frameon=False,
        fontsize=8,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ENTRY / "images" / "transfer.png", dpi=170)
    plt.close(fig)


def secondary():
    bycase = {r["case"]: r for r in readrows()}
    out = []

    def record(name, seed, rows, cols, comparisons=()):
        if not rows:
            return
        subjects = (
            [normalized(bycase[r["case"]]["subject"]) for r in rows]
            if name.startswith("rescue_")
            else None
        )
        vals, boot = interval(rows, cols, subjects)
        terms = [(k, vals[:, i], boot[:, i]) for i, k in enumerate(cols)]
        for first, second in comparisons:
            i, j = cols.index(first), cols.index(second)
            terms.append(
                (
                    first + "_minus_" + second,
                    vals[:, i] - vals[:, j],
                    boot[:, i] - boot[:, j],
                )
            )
        for k, v, b in terms:
            lo, hi = np.quantile(b, [0.025, 0.975])
            out.append(
                {
                    "study": name,
                    "seed": seed,
                    "condition": k,
                    "n": len(v),
                    "count": v.sum(),
                    "estimate": v.mean(),
                    "lo95": lo,
                    "hi95": hi,
                }
            )

    def read(name):
        return json.loads((RESULTS / name).read_text())

    for f in sorted(RESULTS.glob("sites*.json")):
        for seed, rows in read(f.name).items():
            record(
                f.stem,
                seed,
                rows,
                ["answer_site", "subject_end"],
                [("answer_site", "subject_end")],
            )
    for f in sorted(RESULTS.glob("geography*.json")):
        for relation in ("capital", "language"):
            rows = [
                dict(
                    rel=relation,
                    **{
                        k: r[k]["wanted"]
                        for k in ("same", "cross", "shuffled_cross", "self")
                    },
                    intrusion=r["cross"]["intrusion"],
                )
                for r in read(f.name)["cases"]
                if r["relation"] == relation
            ]
            record(
                f.stem + "_" + relation,
                42,
                rows,
                ["same", "cross", "shuffled_cross", "self", "intrusion"],
                [("cross", "shuffled_cross"), ("cross", "same")],
            )
    for f in sorted(RESULTS.glob("rescue*.json")):
        if f.stem.startswith("rescue_controls_"):
            groups = [dict(**r, rel=bycase[r["case"]]["rel"]) for r in read(f.name)]
            record(
                f.stem,
                42,
                groups,
                ["fit", "shuffle", "mean_key"],
                [("fit", "mean_key")],
            )
            record(
                f.stem + "_wrong",
                42,
                [r for r in groups if r["wrong_subject"] is not None],
                ["fit", "wrong_subject"],
                [("fit", "wrong_subject")],
            )
            continue
        rows = [dict(**r, rel=bycase[r["case"]]["rel"]) for r in read(f.name)["cases"]]
        record(f.stem, 42, rows, ["fit", "shuffle"], [("fit", "shuffle")])
    for f in sorted(RESULTS.glob("sensitivity*.json")):
        base = read(f.name.removeprefix("sensitivity_").replace(".json", "_42.json"))
        rows = read(f.name)["cases"]
        for row, b in zip(rows, base, strict=True):
            assert (row["donor"], row["recipient"]) == (b["donor"], b["recipient"])
            row["pc256"] = b["fit"]
        record(
            f.stem,
            42,
            rows,
            ["pc256", "full_42", "full_43", "supported", "same_answer_shuffle"],
            [
                ("pc256", "same_answer_shuffle"),
                ("full_42", "pc256"),
                ("full_43", "pc256"),
            ],
        )
    if (RESULTS / "chain.json").exists():
        ch = read("chain.json")
        for seed in ("42", "43"):
            record("chain", seed, ch[seed], ["direct", "chain"], [("chain", "direct")])
    for tag, matched in (
        ("large_to_lfm", "qwen_to_lfm_common_large"),
        ("llada_to_qwen", "lfm_to_qwen_common_llada"),
    ):
        for seed in (42, 43):
            f = f"{matched}_{seed}.json"
            if not (RESULTS / f).exists():
                continue
            base = read(f)
            rows = read(f"{tag}_{seed}.json")
            for row, b in zip(rows, base, strict=True):
                assert (row["donor"], row["recipient"]) == (b["donor"], b["recipient"])
                row["matched"] = b["fit"]
            record(
                "matched_" + tag, seed, rows, ["fit", "matched"], [("fit", "matched")]
            )
    if (RESULTS / "diffusion_prefix.json").exists():
        for seed, rows in read("diffusion_prefix.json").items():
            base = read(f"llada_to_qwen_{seed}.json")
            for row, b in zip(rows, base, strict=True):
                assert (row["donor"], row["recipient"]) == (b["donor"], b["recipient"])
                row["full_prompt"] = b["fit"]
            record(
                "diffusion_context",
                seed,
                rows,
                ["prefix", "full_prompt"],
                [("prefix", "full_prompt")],
            )
    for path in sorted(RESULTS.glob("groups_*.json")):
        data = read(path.name)
        for seed in ("42", "43"):
            record(
                path.stem,
                seed,
                data[seed],
                ["exact", "same_answer", "same_relation"],
                [("exact", "same_answer"), ("same_answer", "same_relation")],
            )
    for path in sorted(RESULTS.glob("stock_*.json")):
        data = read(path.name)
        record(
            path.stem,
            42,
            data,
            ["native_own", "fit", "shuffle", "self_swap"],
            [("fit", "shuffle")],
        )
    with (RESULTS / "secondary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=out[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    summarize()
    secondary()
