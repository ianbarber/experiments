"""Calibrate seed variation at Kimi's angular sizes on OpenBookQA."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from attribution import ROOT, rotation, unit_tangent
from pilot import evaluate, read_questions
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def main(lfm, scratch):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    out = ROOT / "results/attribution"
    angles = json.loads((out / "design.json").read_text())["radians"]
    tok = AutoTokenizer.from_pretrained(lfm, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        lfm, dtype=torch.bfloat16, local_files_only=True, device_map="cuda"
    ).eval()
    ids = torch.tensor([tok.convert_tokens_to_ids(k) for k in angles], device="cuda")
    theta = torch.tensor(list(angles.values()), device="cuda")[:, None]
    weight = model.get_input_embeddings().weight
    norm = weight[ids].float().norm(dim=1, keepdim=True)
    src = F.normalize(weight[ids].float())
    group, letters = read_questions(tok, scratch / "attribution", ("OpenBookQA",))
    with (out / "choices.csv").open() as f:
        old = {r["id"]: r for r in csv.DictReader(f) if r["subset"] == "OpenBookQA"}
    records = {r[1]: {"id": r[1], "gold": r[3]} for r in group}
    for seed in range(42, 74):
        z = torch.from_numpy(
            np.random.default_rng(seed).standard_normal(src.shape).astype(np.float32)
        ).cuda()
        table = weight.clone()
        table[ids] = (rotation(src, unit_tangent(src, z), theta) * norm).to(
            weight.dtype
        )
        predictions = evaluate(model, table, group, letters, False)
        for (_, k), (choice, _) in predictions.items():
            if seed < 47:
                assert int(old[k][f"random_matched_{seed}"]) == choice
            records[k][str(seed)] = choice
        print(
            seed, sum(r[str(seed)] == r["gold"] for r in records.values()), flush=True
        )
    with (out / "openbook_random.csv").open("w", newline="") as f:
        wr = csv.DictWriter(
            f, fieldnames=list(next(iter(records.values()))), lineterminator="\n"
        )
        wr.writeheader()
        wr.writerows(records.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lfm", type=Path)
    p.add_argument("scratch", type=Path)
    args = p.parse_args()
    main(args.lfm, args.scratch)
