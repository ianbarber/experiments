"""Score one seeded block per WikiText-2 raw test article."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from pilot import DEVICE, SEED, fit, shifted_table
from transformers import AutoModelForCausalLM, AutoTokenizer


def sample_articles(tokenizer, parquet):
    articles = []
    for line in pq.read_table(parquet).column("text").to_pylist():
        stripped = line.strip()
        if (
            stripped.startswith("= ")
            and not stripped.startswith("= =")
            and stripped.endswith(" =")
        ):
            articles.append([])
        if articles:
            articles[-1].append(line)
    rng = np.random.default_rng(SEED)
    blocks, starts = [], []
    for index, lines in enumerate(articles):
        tokens = tokenizer.encode("\n".join(lines), add_special_tokens=False)
        if len(tokens) < 256:
            continue
        start = int(rng.integers(len(tokens) - 255))
        blocks.append(tokens[start : start + 256])
        starts.append({"article": index, "offset": start})
    return torch.tensor(blocks, device=DEVICE), starts


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(args.lfm, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.lfm, dtype=torch.bfloat16, device_map=DEVICE, local_files_only=True
    ).eval()
    weight = model.get_input_embeddings().weight
    ids, aligned, shuffled, _ = fit(args.lfm, args.scratch, weight)
    norms = weight[ids].float().norm(dim=1, keepdim=True)
    blocks, trials = sample_articles(tokenizer, args.scratch / "wikitext.parquet")
    for name, target in [
        ("native", None),
        ("aligned10", aligned),
        ("shuffle10", shuffled),
    ]:
        table = (
            weight if target is None else shifted_table(weight, ids, target, norms, 0.1)
        )
        offset = 0
        for batch in blocks.split(4):
            hidden = model.model(
                inputs_embeds=F.embedding(batch[:, :-1], table), use_cache=False
            ).last_hidden_state
            logits = model.get_output_embeddings()(hidden).float()
            nll = F.cross_entropy(
                logits.transpose(1, 2), batch[:, 1:], reduction="none"
            ).mean(1)
            for row, loss in zip(trials[offset:], nll.tolist()):
                row[name] = loss
            offset += len(batch)
    report = {
        "articles": len(trials),
        "scored_tokens": len(trials) * 255,
        "perplexity": {},
    }
    for name in ["native", "aligned10", "shuffle10"]:
        loss = np.array([row[name] for row in trials])
        diff = loss - np.array([row["native"] for row in trials])
        idx = np.random.default_rng(SEED).integers(
            len(trials), size=(10000, len(trials))
        )
        report["perplexity"][name] = {
            "ppl": float(np.exp(loss.mean())),
            "mean_nll_change": float(diff.mean()),
            "ci95_nll_change": np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist(),
        }
    (args.results / "prose.json").write_text(
        json.dumps({"summary": report, "trials": trials}, indent=2) + "\n"
    )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["lfm", "scratch", "results"]:
        p.add_argument(key, type=Path)
    run(p.parse_args())
