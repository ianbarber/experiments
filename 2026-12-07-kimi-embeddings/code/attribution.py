"""Factor the ten format-token edit into direction, displacement and donor."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from pilot import (
    SEED,
    SUBSETS,
    evaluate,
    fit,
    read_questions,
    shared_rows,
    shifted_table,
)
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://huggingface.co/datasets/allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454/main/test-00000-of-00001.parquet"
SEEDS = range(42, 47)
ROOT = Path(__file__).resolve().parents[1]


def unit_tangent(src, target):
    return F.normalize(target - (target * src).sum(1, keepdim=True) * src)


def rotation(src, tangent, angle):
    return angle.cos() * src + angle.sin() * tangent


def other_donors(lfm, qwen, scratch, weight, edit_ids):
    # Both ordinary vocabularies use the GPT-2 ByteLevel alphabet, so the same
    # vocabulary spelling decodes to the same byte string (outside added tokens).
    lt, qt = [json.loads((p / "tokenizer.json").read_text()) for p in (lfm, qwen)]
    assert all(t["decoder"]["type"] == "ByteLevel" for t in (lt, qt))
    qv = qt["model"]["vocab"]
    skip = {r["id"] for r in qt["added_tokens"]}
    li_to_qi = {
        i: qv[s]
        for s, i in lt["model"]["vocab"].items()
        if s in qv and qv[s] not in skip
    }
    pairs = shared_rows(lfm, scratch / "tiktoken.model")
    keep = np.array([i in li_to_qi for i in pairs[:, 0]])
    folds = np.random.default_rng(SEED).permutation(len(pairs)) % 4
    pairs, folds = pairs[keep], folds[keep]
    lookup = {i: r for r, i in enumerate(pairs[:, 0])}
    selected = [lookup[i] for i in edit_ids.tolist()]
    y = F.normalize(weight[pairs[:, 0]].float())
    kimi = torch.from_file(
        str(scratch / "kimi.bf16"), size=163840 * 7168, dtype=torch.bfloat16
    ).view(163840, 7168)
    shard = next(qwen.glob("*.safetensors"))
    with safe_open(shard, framework="pt") as fh:
        qw = fh.get_tensor("model.language_model.embed_tokens.weight")
    out = {}
    for name, table, index in [
        ("kimi", kimi, pairs[:, 1]),
        ("qwen", qw, [li_to_qi[i] for i in pairs[:, 0]]),
    ]:
        x = F.normalize(table[index].to("cuda", torch.float32))
        predictions = torch.empty_like(y[selected])
        for fold in range(4):
            slots = np.flatnonzero(folds[selected] == fold)
            if not len(slots):
                continue
            xc, yc = x[folds != fold], y[folds != fold]
            xm, ym = xc.mean(0), yc.mean(0)
            xc -= xm
            yc -= ym
            gram = xc.T @ xc
            gram.diagonal().add_(0.1 * gram.diagonal().mean())
            coef = torch.cholesky_solve(xc.T @ yc, torch.linalg.cholesky(gram))
            predictions[slots] = F.normalize(
                (x[np.asarray(selected)[slots]] - xm) @ coef + ym
            )
        out[name] = predictions
    return out, len(pairs)


def design(args, weight, tokenizer, decompose=False):
    format_text = ["Question:", "Answer:", "\n", "."] + [c + "." for c in "ABCDE"]
    ids = torch.tensor(
        sorted(
            {
                i
                for s in format_text
                for i in tokenizer.encode(s, add_special_tokens=False)
            }
        ),
        device="cuda",
    )
    assert len(ids) == 10
    all_ids, targets, _, _ = fit(args.lfm, args.scratch, weight)
    idx = torch.searchsorted(all_ids, ids)
    assert torch.equal(all_ids[idx], ids)
    target = targets[idx]
    native = weight[ids].float()
    norm = native.norm(dim=1, keepdim=True)
    src = F.normalize(native)
    tangent = unit_tangent(src, target)
    cosine = (src * target).sum(1, keepdim=True).clamp(-1, 1)
    theta = torch.atan2(0.1 * torch.sqrt(1 - cosine.square()), 0.9 + 0.1 * cosine)
    const = torch.full_like(theta, 0.10)
    orig = shifted_table(weight, ids, target, norm, 0.1)[ids]

    def rows(t, angle):
        return (rotation(src, t, angle) * norm).to(weight.dtype)

    variants = {
        "native": weight[ids],
        "kimi": orig,
        "reverse": rows(-tangent, theta),
        "kimi_fixed": rows(tangent, const),
    }
    # Equivalent native-component attenuation with the tangential part removed.
    variants["radial"] = (native * theta.cos()).to(weight.dtype)
    model_tok = json.loads((args.lfm / "tokenizer.json").read_text())
    special = {r["id"] for r in model_tok["added_tokens"]}
    ordinary = sorted(set(model_tok["model"]["vocab"].values()) - special)
    mean = F.normalize(weight[ordinary].float()).mean(0, keepdim=True)
    variants["lfm_mean_fixed"] = rows(unit_tangent(src, mean), const)
    for seed in SEEDS:
        z = torch.from_numpy(
            np.random.default_rng(seed).standard_normal(src.shape).astype(np.float32)
        ).cuda()
        rand = unit_tangent(src, z)
        variants[f"random_matched_{seed}"] = rows(rand, theta)
        variants[f"random_fixed_{seed}"] = rows(rand, const)
        order = np.random.default_rng(seed).permutation(len(ids))
        perm = np.empty_like(order)
        perm[order] = np.roll(order, 1)
        variants[f"kimi_permuted_{seed}"] = rows(tangent, theta[perm])
    common, count = other_donors(args.lfm, args.qwen, args.scratch, weight, ids)
    for name, target in common.items():
        variants[name + "_common_fixed"] = rows(unit_tangent(src, target), const)
    angles = {
        tokenizer.convert_ids_to_tokens(i): float(a)
        for i, a in zip(ids.tolist(), theta.flatten().tolist())
    }
    meta = {"radians": angles, "common_anchors": count, "seeds": list(SEEDS)}
    if decompose:
        axis = unit_tangent(src, mean)
        load = (tangent * axis).sum(1, keepdim=True)
        remaining = tangent - load * axis
        variants["lfm_mean_matched"] = rows(axis, theta)
        variants["mean_component"] = rows(axis, theta * load)
        variants["residual_component"] = rows(
            F.normalize(remaining), theta * remaining.norm(dim=1, keepdim=True)
        )
        variants["lfm_mean_reverse_fixed"] = rows(-axis, const)
        meta["mean_direction_cosine"] = {
            tokenizer.convert_ids_to_tokens(i): float(c)
            for i, c in zip(ids.tolist(), load.flatten().tolist())
        }
    return ids, variants, meta


def questions(args, tok):
    raw = args.scratch / "attribution" / "openbook.parquet"
    raw.parent.mkdir(exist_ok=True)
    if not raw.exists():
        with urlopen(URL, timeout=90) as r:
            raw.write_bytes(r.read())
    t = pq.read_table(raw)
    t = t.rename_columns(
        ["question" if s == "question_stem" else s for s in t.column_names]
    )
    pq.write_table(t, raw.parent / "OpenBookQA.parquet")
    groups = [
        read_questions(tok, args.scratch, SUBSETS),
        read_questions(tok, args.scratch, ("CommonsenseQA",)),
        read_questions(tok, raw.parent, ("OpenBookQA",)),
    ]
    return groups, hashlib.sha256(raw.read_bytes()).hexdigest()


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(
        args.lfm, local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    tok = AutoTokenizer.from_pretrained(args.lfm, local_files_only=True)
    groups, digest = questions(args, tok)
    weight = model.get_input_embeddings().weight
    ids, variants, meta = design(args, weight, tok)
    meta["openbook_sha256"] = digest
    meta["conditions"] = list(variants)
    out = ROOT / "results/attribution"
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.json").write_text(json.dumps(meta, indent=2) + "\n")
    original = {
        (r["subset"], r["id"]): r
        for r in json.loads((ROOT / "results/followup/trials.json").read_text())
    }
    trials = {
        (s, k): {"subset": s, "id": k, "gold": gold}
        for data, _ in groups
        for s, k, _, gold, _ in data
    }
    for name, values in variants.items():
        table = weight.clone()
        table[ids] = values
        for group, letters in groups:
            pred = evaluate(
                model, table, group, letters, check_native=(name == "native")
            )
            for key, (choice, _) in pred.items():
                if name in ("native", "kimi") and key in original:
                    assert (
                        choice
                        == original[key]["native" if name == "native" else "format10"][
                            0
                        ]
                    )
                trials[key][name] = choice
        print(
            name,
            [
                (
                    s,
                    sum(
                        r[name] == r["gold"]
                        for r in trials.values()
                        if r["subset"] == s
                    ),
                )
                for s in (*SUBSETS, "CommonsenseQA", "OpenBookQA")
            ],
            flush=True,
        )
        # Keep one complete public table when a run finishes. Intermediate work stays in scratch.
        with (args.scratch / "attribution" / "progress.csv").open(
            "w", newline=""
        ) as fh:
            wr = csv.DictWriter(
                fh, fieldnames=list(next(iter(trials.values()))), lineterminator="\n"
            )
            wr.writeheader()
            wr.writerows(trials.values())
    (out / "choices.csv").write_bytes(
        (args.scratch / "attribution" / "progress.csv").read_bytes()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("lfm", "qwen", "scratch"):
        p.add_argument(key, type=Path)
    main(p.parse_args())
