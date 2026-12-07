"""Nominate input edits using calibration gradients, then evaluate locked row sets."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from attribution import rotation, unit_tangent
from discovery_data import TASKS, samples
from pilot import fit, shifted_table
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parents[1] / "results" / "discovery"


def batches(rows, size):
    order = sorted(rows, key=lambda r: len(r[1]))
    for i in range(0, len(order), size):
        yield order[i : i + size]


def forward(model, table, head, batch, task, grad=False):
    lengths = [len(r[1]) for r in batch]
    ids = torch.tensor(
        [r[1] + [0] * (max(lengths) - len(r[1])) for r in batch], device="cuda"
    )
    x = F.embedding(ids, table).detach().requires_grad_(grad)
    h = model.model(inputs_embeds=x, use_cache=False).last_hidden_state
    last = h[
        torch.arange(len(batch), device="cuda"),
        torch.tensor(lengths, device="cuda") - 1,
    ].float()
    if task == "LAMBADA":
        logits = last @ head.T
    else:
        width = max(len(r[2]) for r in batch)
        choices = torch.tensor(
            [r[2] + [0] * (width - len(r[2])) for r in batch], device="cuda"
        )
        logits = (last[:, None, :] * head[choices]).sum(2)
        valid = (
            torch.arange(width, device="cuda")[None, :]
            < torch.tensor([len(r[2]) for r in batch], device="cuda")[:, None]
        )
        logits = logits.masked_fill(~valid, -float("inf"))
    gold = torch.tensor([r[3] for r in batch], device="cuda")
    logp = logits.log_softmax(1).gather(1, gold[:, None]).flatten()
    pred = logits.argmax(1)
    correct = (pred == gold).float()
    if task == "BLiMP":
        correct = torch.where(logits[:, 0] == logits[:, 1], 0.5, correct)
    return x, ids, logp, pred, correct


def rank(model, weight, head, delta, ids, cal, task):
    total = np.zeros(len(weight))
    freq = Counter()
    for batch in batches(cal, 8):
        x, token_ids, logp, _, _ = forward(model, weight, head, batch, task, True)
        derivative = torch.autograd.grad(logp.sum(), x)[0]
        changes = (
            (derivative.float() * delta[token_ids].float())
            .sum(-1)
            .detach()
            .cpu()
            .numpy()
        )
        for row, values in zip(batch, changes):
            seq = row[1]
            np.add.at(total, seq, values[: len(seq)])
            freq.update(set(seq))
    eligible = [i for i in ids.tolist() if freq[i] >= 5]
    order = sorted(eligible, key=lambda i: (-total[i], i))
    selected = [i for i in order if total[i] > 0][:10]
    frequent = sorted(eligible, key=lambda i: (-freq[i], i))[:10]
    return (
        selected,
        frequent,
        {i: (float(total[i] / len(cal)), freq[i]) for i in set(selected + frequent)},
    )


def replace_rows(base, table, indices):
    out = base.clone()
    out[indices] = table[indices]
    return out


def evaluate(model, head, table, rows, task):
    out = {}
    with torch.inference_mode():
        for batch in batches(rows, 24):
            _, _, lp, pred, correct = forward(model, table, head, batch, task)
            for r, score, choice, hit in zip(
                batch, lp.tolist(), pred.tolist(), correct.tolist()
            ):
                out[r[0]] = (hit, score, choice)
    return out


def build_tables(lfm, scratch, base):
    ids, kimi, shuffle, _ = fit(lfm, scratch, base)
    norm = base[ids].float().norm(dim=1, keepdim=True)
    full = shifted_table(base, ids, kimi, norm, 0.1)
    shuffled = shifted_table(base, ids, shuffle, norm, 0.1)
    src = F.normalize(base[ids].float())
    tokenizer_json = json.loads((lfm / "tokenizer.json").read_text())
    excluded = {r["id"] for r in tokenizer_json["added_tokens"]}
    rows = sorted(set(tokenizer_json["model"]["vocab"].values()) - excluded)
    axis = unit_tangent(src, F.normalize(base[rows].float()).mean(0, keepdim=True))
    cosine = (kimi * src).sum(1, keepdim=True).clamp(-1, 1)
    theta = torch.atan2(0.1 * (1 - cosine.square()).sqrt(), 0.9 + 0.1 * cosine)
    mean = base.clone()
    mean_match = base.clone()
    mean[ids] = (rotation(src, axis, torch.full_like(theta, 0.10)) * norm).to(
        base.dtype
    )
    mean_match[ids] = (rotation(src, axis, theta) * norm).to(base.dtype)
    del src, axis, kimi, shuffle
    return ids, full, shuffled, mean, mean_match


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.lfm, local_files_only=True)
    data, hashes = samples(tok, args.scratch)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.lfm, local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
        )
        .eval()
        .requires_grad_(False)
    )
    base = model.get_input_embeddings().weight
    assert model.get_output_embeddings().weight.data_ptr() == base.data_ptr()
    head = base.float()
    ids, full, shuffled, mean, mean_match = build_tables(args.lfm, args.scratch, base)
    delta = full.float() - base.float()
    old = sorted(
        {
            i
            for s in ["Question:", "Answer:", "\n", ".", "A.", "B.", "C.", "D.", "E."]
            for i in tok.encode(s, add_special_tokens=False)
        }
    )
    nominated = {}
    frequent = {}
    details = {}
    for task in TASKS:
        sel, fr, stats = rank(model, base, head, delta, ids, data[task][0], task)
        nominated[task] = sel
        frequent[task] = fr

        def detail(ix, stats=stats):
            return [
                {
                    "id": i,
                    "token": tok.convert_ids_to_tokens(i),
                    "calibration_docs": stats[i][1],
                    "predicted_logp_change": stats[i][0],
                }
                for i in ix
            ]

        details[task] = {"selected": detail(sel), "frequency": detail(fr)}
        print("locked", task, [tok.convert_ids_to_tokens(i) for i in sel], flush=True)
    (OUT / "selections.json").write_text(
        json.dumps({"input_hashes": hashes, "old_ids": old, "tasks": details}, indent=2)
        + "\n"
    )
    manifest = [
        {"task": t, "split": s, "id": r[0], "stratum": r[4]}
        for t in TASKS
        for s, rs in zip(("calibration", "test"), data[t])
        for r in rs
    ]
    with (OUT / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(manifest)
    del delta
    for t in TASKS:
        held = data[t][1]

        def variants(t=t):
            yield "native", base
            yield "full", full
            yield "shuffled", shuffled
            yield "mean_fixed", mean
            yield "mean_matched", mean_match
            yield "old_ten", replace_rows(base, full, old)
            yield "except_old", replace_rows(full, base, old)
            for source in TASKS:
                yield "from_" + source, replace_rows(base, full, nominated[source])
            yield "except_selected", replace_rows(full, base, nominated[t])
            yield "frequency", replace_rows(base, full, frequent[t])
            yield "selected_shuffled", replace_rows(base, shuffled, nominated[t])
            yield "selected_mean", replace_rows(base, mean_match, nominated[t])

        with (OUT / (t + ".csv")).open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "id",
                    "stratum",
                    "condition",
                    "correct",
                    "logp",
                    "prediction_id_or_index",
                ]
            )
            for name, table in variants():
                scores = evaluate(model, head, table, held, t)
                for r in held:
                    w.writerow([r[0], r[4], name, *scores[r[0]]])
                f.flush()
                print(
                    t,
                    name,
                    "accuracy",
                    sum(s[0] for s in scores.values()) / len(held),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lfm", type=Path)
    p.add_argument("scratch", type=Path)
    run(p.parse_args())
