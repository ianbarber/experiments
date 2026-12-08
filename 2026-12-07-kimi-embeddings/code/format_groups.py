"""A factorial ablation of the two label words and eight other format tokens."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from attribution import ROOT, questions
from pilot import evaluate, fit, shifted_table
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(args.lfm, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.lfm, device_map="cuda", dtype=torch.bfloat16, local_files_only=True
    ).eval()
    w = model.get_input_embeddings().weight
    shared, targets, _, _ = fit(args.lfm, args.scratch, w)
    label = ["Question", "Answer"]
    other = [*"ABCDE", ":", ".", "\n"]
    all_ids = [tok.encode(s, add_special_tokens=False) for s in label + other]
    assert all(len(z) == 1 for z in all_ids) and len({z[0] for z in all_ids}) == 10
    ids = torch.tensor([z[0] for z in all_ids], device="cuda")
    slots = torch.searchsorted(shared, ids)
    assert torch.equal(shared[slots], ids)
    edited = shifted_table(
        w, ids, targets[slots], w[ids].float().norm(dim=1, keepdim=True), 0.10
    )[ids]
    groups, _ = questions(args, tok)
    trials = {
        (s, k): {"subset": s, "id": k, "gold": gold}
        for g, _ in groups
        for s, k, _, gold, _ in g
    }
    names = ("native", "two", "eight", "ten")
    for name, mask in zip(names, ([], range(2), range(2, 10), range(10))):
        table = w.clone()
        if len(mask):
            table[ids[list(mask)]] = edited[list(mask)]
        for g, letters in groups:
            for key, (a, _) in evaluate(
                model, table, g, letters, check_native=name == "native"
            ).items():
                trials[key][name] = a
    ref = list(csv.DictReader((ROOT / "results/attribution/choices.csv").open()))
    assert len(trials) == len(ref)
    for r in ref:
        v = trials[r["subset"], r["id"]]
        assert (v["native"], v["ten"]) == (int(r["native"]), int(r["kimi"]))
    path = ROOT / "results/attribution"
    with (path / "format_groups.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(next(iter(trials.values()))), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(trials.values())
    estimates = {}
    for dataset in sorted({s for s, k in trials}):
        rr = [r for (s, k), r in trials.items() if s == dataset]
        scores = np.array(
            [[r[name] == r["gold"] for name in names] for r in rr], dtype=float
        ).T
        native, two, eight, ten = scores
        effects = {
            "two_minus_native": two - native,
            "eight_minus_native": eight - native,
            "ten_minus_native": ten - native,
            "two_minus_eight": two - eight,
            "ten_minus_two": ten - two,
            "ten_minus_eight": ten - eight,
            "interaction": ten - two - eight + native,
        }
        v = np.stack(list(effects.values()), axis=-1)
        rng = np.random.default_rng(42)
        draws = np.concatenate(
            [v[rng.integers(len(rr), size=(100, len(rr)))].mean(1) for _ in range(100)]
        )
        intervals = np.quantile(draws, [0.025, 0.975], axis=0).T
        estimates[dataset] = {
            "n": len(rr),
            "correct": dict(zip(names, scores.sum(axis=1).astype(int).tolist())),
            "pp": {
                k: [100 * float(x.mean()), *(100 * ci).tolist()]
                for (k, x), ci in zip(effects.items(), intervals)
            },
        }
    (path / "format_groups.json").write_text(json.dumps(estimates, indent=2) + "\n")
    print(estimates, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("lfm", "scratch"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
