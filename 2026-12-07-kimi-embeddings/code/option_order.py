"""Cross all four cyclic option positions for each OpenBookQA item."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from attribution import ROOT, SEEDS, design, questions
from pilot import evaluate, read_questions
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(args.lfm, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.lfm, local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    weight = model.get_input_embeddings().weight
    ids, variants, meta = design(args, weight, tok, decompose=True)
    groups, _ = questions(args, tok)
    component_names = [
        "lfm_mean_matched",
        "mean_component",
        "residual_component",
        "lfm_mean_reverse_fixed",
    ]
    component_records = {
        (subset, key): {"subset": subset, "id": key, "gold": gold}
        for group, _ in groups
        for subset, key, _, gold, _ in group
    }
    for name in component_names:
        table = weight.clone()
        table[ids] = variants[name]
        for group, letters in groups:
            for key, (choice, _) in evaluate(
                model, table, group, letters, False
            ).items():
                component_records[key][name] = choice
        print("component", name, flush=True)
    out = ROOT / "results/attribution"
    (out / "mean_projection.json").write_text(
        json.dumps(meta["mean_direction_cosine"], indent=2) + "\n"
    )
    with (out / "components.csv").open("w", newline="") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=list(next(iter(component_records.values()))),
            lineterminator="\n",
        )
        wr.writeheader()
        wr.writerows(component_records.values())
    cache = args.scratch / "attribution"
    if not (cache / "OpenBookQA.parquet").exists():
        questions(args, tok)
    items = pq.read_table(cache / "OpenBookQA.parquet").to_pylist()
    samples = []
    for row in items:
        ch = row["choices"]
        labels = ch["label"]
        text = ch["text"]
        assert labels == ["A", "B", "C", "D"]
        for turn in range(4):
            samples.append(
                {
                    **row,
                    "id": row["id"] + "@" + str(turn),
                    "answerKey": labels[(labels.index(row["answerKey"]) - turn) % 4],
                    "choices": {"label": labels, "text": text[turn:] + text[:turn]},
                }
            )
    pq.write_table(pa.Table.from_pylist(samples), cache / "Orders.parquet")
    rows, letters = read_questions(tok, cache, ("Orders",))
    records = {
        k: {
            "id": k.rsplit("@", 1)[0],
            "rotation": int(k.rsplit("@", 1)[1]),
            "gold": gold,
        }
        for _, k, _, gold, _ in rows
    }
    conditions = [
        "native",
        "kimi",
        "reverse",
        "lfm_mean_fixed",
        "kimi_common_fixed",
        "qwen_common_fixed",
        *[f"random_matched_{s}" for s in SEEDS],
    ]
    for name in conditions:
        table = weight.clone()
        table[ids] = variants[name]
        for (_, k), (choice, _) in evaluate(
            model, table, rows, letters, name == "native"
        ).items():
            records[k][name] = choice
        print(name, sum(r[name] == r["gold"] for r in records.values()), flush=True)
    ordered = sorted(records.values(), key=lambda r: (r["id"], r["rotation"]))
    out = ROOT / "results/attribution"
    with (out / "option_order.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(ordered[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(ordered)
    assert all(
        {r["gold"] for r in ordered[j : j + 4]} == set(range(4))
        for j in range(0, len(ordered), 4)
    )
    rates = {
        n: np.asarray([r[n] == r["gold"] for r in ordered]).reshape(-1, 4).mean(1)
        for n in conditions
    }
    rates["random_matched"] = np.asarray(
        [rates[f"random_matched_{s}"] for s in SEEDS]
    ).mean(0)
    rng = np.random.default_rng(1207)
    ix = rng.integers(len(items), size=(10000, len(items)))
    comparisons = {}
    for a, b in [
        ("kimi", "native"),
        ("kimi", "reverse"),
        ("kimi", "random_matched"),
        ("lfm_mean_fixed", "native"),
        ("kimi_common_fixed", "qwen_common_fixed"),
    ]:
        difference = rates[a] - rates[b]
        comparisons[f"{a}_minus_{b}"] = {
            "mean": float(difference.mean()),
            "ci95": np.quantile(difference[ix].mean(1), [0.025, 0.975]).tolist(),
        }
    summary = {
        "questions": len(items),
        "presentations": len(rows),
        "accuracy": {n: float(r.mean()) for n, r in rates.items()},
        "paired": comparisons,
    }
    (out / "option_order.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("lfm", "qwen", "scratch"):
        p.add_argument(key, type=Path)
    main(p.parse_args())
