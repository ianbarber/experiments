"""Cross-fit Kimi's static embeddings and evaluate input-only shifts in LFM."""

import argparse
import base64
import json
import string
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda"
SEED = 1207
SUBSETS = ("ARC-Challenge", "ARC-Easy")
CONDITIONS = {
    "native": 0,
    "aligned25": 0.25,
    "shuffle25": 0.25,
    "aligned10": 0.1,
    "aligned50": 0.5,
}


def shared_rows(lfm, kimi_vocab):
    # Invert the GPT-2 ByteLevel alphabet, including leading-space markers.
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    surrogate = dict(zip(visible, visible))
    surrogate.update(
        {256 + i: b for i, b in enumerate(b for b in range(256) if b not in visible)}
    )
    decoder = {chr(c): b for c, b in surrogate.items()}
    with kimi_vocab.open("rb") as stream:
        kimi = {
            base64.b64decode(raw): int(rank)
            for raw, rank in (line.split() for line in stream)
        }
    tok = json.loads((lfm / "tokenizer.json").read_text())
    assert tok["decoder"]["type"] == "ByteLevel"
    added = {r["id"] for r in tok["added_tokens"]}
    pairs = []
    for symbol, row in tok["model"]["vocab"].items():
        if row in added:
            continue
        raw = bytes(decoder[c] for c in symbol)
        if raw in kimi:
            pairs.append((row, kimi[raw]))
    return np.asarray(sorted(pairs), dtype=np.int64)


def fit(lfm, scratch, weight):
    pairs = shared_rows(lfm, scratch / "tiktoken.model")
    ids = torch.tensor(pairs[:, 0], device=DEVICE)
    source = torch.from_file(
        str(scratch / "kimi.bf16"), size=163840 * 7168, dtype=torch.bfloat16
    ).view(163840, 7168)
    x = F.normalize(source[torch.from_numpy(pairs[:, 1])].to(DEVICE, torch.float32))
    y = F.normalize(weight[ids].float())
    folds = torch.tensor(
        np.random.default_rng(SEED).permutation(len(pairs)) % 4, device=DEVICE
    )
    prediction = torch.empty_like(y)
    for fold in range(4):
        train, test = folds != fold, folds == fold
        xc, yc = x[train], y[train]
        xm, ym = xc.mean(0), yc.mean(0)
        xc -= xm
        yc -= ym
        gram = xc.T @ xc
        penalty = 0.1 * gram.diagonal().mean()
        gram.diagonal().add_(penalty)
        mapping = torch.cholesky_solve(xc.T @ yc, torch.linalg.cholesky(gram))
        prediction[test] = F.normalize((x[test] - xm) @ mapping + ym)
    cosine = (prediction * y).sum(1).clamp(-1, 1)
    shuffle = np.random.default_rng(SEED + 1).permutation(len(pairs))
    # A cyclic shift in randomized order gives a derangement.
    peer = np.empty_like(shuffle)
    peer[shuffle] = np.roll(shuffle, 1)
    random_target = prediction[torch.tensor(peer, device=DEVICE)]
    tangent = F.normalize(random_target - (random_target * y).sum(1, keepdim=True) * y)
    ctrl = (
        y * cosine[:, None]
        + tangent * (1 - cosine.square()).clamp_min(0).sqrt()[:, None]
    )
    assert ((ctrl * y).sum(1) - cosine).abs().max() < 2e-5
    meta = {
        "matched_rows": len(ids),
        "mean_crossfit_cosine": cosine.mean().item(),
        "mean_mismatched_cosine": (random_target * y).sum(1).mean().item(),
    }
    print(meta, flush=True)
    return ids, prediction, ctrl, meta


def shifted_table(weight, ids, target, norm, alpha):
    table = weight.clone()
    table[ids] = (
        F.normalize(weight[ids].float() * (1 - alpha) + alpha * norm * target) * norm
    ).to(weight.dtype)
    return table


def read_questions(tokenizer, scratch, subsets=SUBSETS):
    rows = []
    letters = [" " + c for c in string.ascii_uppercase[:6]]
    candidates = [
        tokenizer.encode(letter, add_special_tokens=False) for letter in letters
    ]
    assert all(len(c) == 1 for c in candidates)
    tokens = [c[0] for c in candidates]
    for subset in subsets:
        examples = pq.read_table(scratch / (subset + ".parquet")).to_pylist()
        for row in examples:
            choices = row["choices"]["text"]
            labels = row["choices"]["label"]
            assert 2 <= len(choices) <= len(letters)
            lines = [
                f"{string.ascii_uppercase[i]}. {text}" for i, text in enumerate(choices)
            ]
            prompt = (
                "Question: " + row["question"] + "\n" + "\n".join(lines) + "\nAnswer:"
            )
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            rows.append(
                (subset, row["id"], ids, labels.index(row["answerKey"]), len(choices))
            )
    for letter, idx in zip(letters, tokens):
        assert tokenizer.encode(
            "Answer:" + letter, add_special_tokens=False
        ) == tokenizer.encode("Answer:", add_special_tokens=False) + [idx]
    return sorted(rows, key=lambda row: len(row[2])), tokens


def evaluate(model, table, rows, candidates, check_native):
    predictions = {}
    output = model.get_output_embeddings().weight[candidates].float()
    for offset in range(0, len(rows), 24):
        batch = rows[offset : offset + 24]
        lengths = [len(row[2]) for row in batch]
        ids = torch.tensor(
            [row[2] + [0] * (max(lengths) - len(row[2])) for row in batch],
            device=DEVICE,
        )
        positions = torch.tensor(lengths, device=DEVICE) - 1
        hidden = model.model(
            inputs_embeds=F.embedding(ids, table), use_cache=False
        ).last_hidden_state
        last = hidden[torch.arange(len(batch), device=DEVICE), positions]
        logits = last.float() @ output.T
        if check_native and offset == 0:
            native = model.model(input_ids=ids, use_cache=False).last_hidden_state
            assert torch.equal(hidden, native)
        for (subset, item, _, gold, count), scores in zip(batch, logits.cpu()):
            choices = scores[:count]
            predictions[(subset, item)] = (
                int(choices.argmax()),
                float(choices.log_softmax(0)[gold]),
            )
    return predictions


def describe(hits, native):
    diff = hits.astype(float) - native
    rng = np.random.default_rng(SEED)
    draws = np.concatenate(
        [
            diff[rng.integers(len(diff), size=(100, len(diff)))].mean(1)
            for _ in range(100)
        ]
    )
    return {
        "correct": int(hits.sum()),
        "n": len(diff),
        "gain": float(diff.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "fixed": int((diff > 0).sum()),
        "broken": int((diff < 0).sum()),
    }


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    args.results.mkdir(exist_ok=True, parents=True)
    tokenizer = AutoTokenizer.from_pretrained(args.lfm, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.lfm, dtype=torch.bfloat16, device_map=DEVICE, local_files_only=True
    ).eval()
    weight = model.get_input_embeddings().weight
    assert weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    ids, aligned, shuffled, report = fit(args.lfm, args.scratch, weight)
    subsets = (*SUBSETS, "CommonsenseQA") if args.followup else SUBSETS
    groups = [SUBSETS, ("CommonsenseQA",)] if args.followup else [SUBSETS]
    question_groups = [
        read_questions(tokenizer, args.scratch, group) for group in groups
    ]
    rows = [row for group, _ in question_groups for row in group]
    candidates = question_groups[0][1]
    assert all(letters == candidates for _, letters in question_groups)
    conditions = (
        {
            "native": 0,
            "aligned10": 0.1,
            "shuffle10": 0.1,
            "format10": 0.1,
            "content10": 0.1,
        }
        if args.followup
        else CONDITIONS
    )
    format_texts = ["Question:", "Answer:", "\n", "."] + [c + "." for c in "ABCDE"]
    format_ids = sorted(
        {t for s in format_texts for t in tokenizer.encode(s, add_special_tokens=False)}
    )
    format_rows = torch.isin(ids, torch.tensor(format_ids, device=DEVICE))
    if args.followup:
        report["format_rows"] = {
            int(t): tokenizer.convert_ids_to_tokens(t)
            for t in ids[format_rows].tolist()
        }
    report["coverage"] = {}
    matched = set(ids.tolist())
    for subset in subsets:
        ids_here = [token for item in rows if item[0] == subset for token in item[2]]
        report["coverage"][subset] = sum(t in matched for t in ids_here) / len(ids_here)
    norm = weight[ids].float().norm(dim=1, keepdim=True)
    results = {}
    for name, alpha in conditions.items():
        if alpha:
            target = shuffled if name.startswith("shuffle") else aligned
            table = shifted_table(weight, ids, target, norm, alpha)
            if name == "format10":
                table[ids[~format_rows]] = weight[ids[~format_rows]]
            elif name == "content10":
                table[ids[format_rows]] = weight[ids[format_rows]]
        else:
            table = weight
        results[name] = {}
        for group, letters in question_groups:
            results[name].update(
                evaluate(model, table, group, letters, check_native=name == "native")
            )
        print("scored", name, flush=True)
    facts = []
    for subset, item, _, gold, _ in rows:
        facts.append(
            {
                "subset": subset,
                "id": item,
                "gold": gold,
                **{name: result[subset, item] for name, result in results.items()},
            }
        )
    (args.results / "trials.json").write_text(
        json.dumps(facts, separators=(",", ":")) + "\n"
    )
    report["benchmarks"] = {}
    for subset in subsets:
        cases = [r for r in facts if r["subset"] == subset]
        correct = {
            name: np.asarray([r[name][0] == r["gold"] for r in cases])
            for name in conditions
        }
        stats = {}
        for name in conditions:
            stats[name] = describe(correct[name], correct["native"])
            stats[name]["mean_choice_logp"] = float(
                np.mean([r[name][1] for r in cases])
            )
        dose = "10" if args.followup else "25"
        stats[f"aligned{dose}_vs_shuffle{dose}"] = describe(
            correct["aligned" + dose], correct["shuffle" + dose]
        )
        report["benchmarks"][subset] = stats
    (args.results / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["lfm", "scratch", "results"]:
        p.add_argument(key, type=Path)
    p.add_argument("--followup", action="store_true")
    main(p.parse_args())
