"""Map pre-answer prompt states across frozen models and inject once during prefill."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from analyze import intervals
from data import RESULTS, WEIGHTS, WORK, prompt, save, scores, words
from student import permute, teacher_cache
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "2026-12-04-platos-key" / "code")
)
from transfer import Coordinates, rotation


def batches(rows):
    order = sorted(
        range(len(rows)),
        key=lambda i: len(rows[i]["context"]) + len(rows[i]["question"]),
    )
    for start in range(0, len(order), 16):
        yield order[start : start + 16]


def inputs(tok, rows, ix):
    return tok(
        [prompt(rows[i]) for i in ix],
        padding=True,
        add_special_tokens=False,
        return_tensors="pt",
    ).to("cuda")


@torch.inference_mode()
def native_states(model, tok, rows):
    states = np.empty((len(rows), model.config.hidden_size), np.float16)
    for ix in batches(rows):
        x = inputs(tok, rows, ix)

        def record(mod, args, out, ix=ix):
            states[ix] = out[:, -1].float().cpu().numpy()

        hook = model.model.layers[15].register_forward_hook(record)
        try:
            model.generate(
                **x,
                max_new_tokens=1,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        finally:
            hook.remove()
    return states


@torch.inference_mode()
def generate(model, tok, rows, table):
    outrows = {}
    for ix in batches(rows):
        x = inputs(tok, rows, ix)
        calls = []

        def patch(mod, args, out, ix=ix, calls=calls, width=x.input_ids.shape[1]):
            if not calls:
                assert out.shape[1] == width and width > 1
                out[:, -1] = torch.as_tensor(
                    table[ix], device=out.device, dtype=out.dtype
                )
                calls.append(True)

        hook = (
            model.model.layers[15].register_forward_hook(patch)
            if table is not None
            else None
        )
        try:
            seq = model.generate(
                **x,
                max_new_tokens=16,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        finally:
            if hook is not None:
                hook.remove()
        assert table is None or len(calls) == 1
        texts = tok.batch_decode(
            seq[:, x.input_ids.shape[1] :], skip_special_tokens=True
        )
        for i, text in zip(ix, texts):
            a = next((s.strip() for s in text.splitlines() if s.strip()), "")
            em, f1 = scores(a, rows[i]["refs"])
            w = words(a)
            contains = any(
                bool(words(ref))
                and any(w[j : j + len(words(ref))] == words(ref) for j in range(len(w)))
                for ref in rows[i]["refs"]
            )
            outrows[i] = (em, f1, len(w), int(contains), a)
    return [outrows[i] for i in range(len(rows))]


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    tok = AutoTokenizer.from_pretrained(
        WEIGHTS / "lfm", padding_side="left", local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        WEIGHTS / "lfm", device_map="cuda", dtype=torch.bfloat16, local_files_only=True
    ).eval()
    rows = json.loads((WORK / "rows.json").read_text())
    train = [r for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] == "test"]
    assert (len(train), len(held)) == (768, 256) and not (
        {r["title"] for r in train} & {r["title"] for r in held}
    )
    rs = train + held
    donor = torch.stack([teacher_cache(r)["state"] for r in rs]).numpy()[:, None, :]
    native = np.concatenate(
        [native_states(model, tok, part) for part in (train, held)]
    )[:, None, :]
    ix = list(range(len(train)))
    h = list(range(len(train), len(rs)))
    x, y = [Coordinates(a, ix, 0, 256) for a in (donor, native)]
    rot = rotation(x, y)
    train_shuffle = permute([(r,) for r in train], 42)
    wrong = permute([(r,) for r in held], 42)
    aligned = y.restore(x.project(h) @ rot)
    variants = {
        "native": None,
        "self": native[h, 0],
        "self_pc": y.restore(y.project(h)),
        "mean": np.broadcast_to(y.mean, (len(h), len(y.mean))),
        "shuffled_map": y.restore(x.project(h) @ rotation(x, y, train_shuffle)),
        "wrong_query": aligned[wrong],
        "fitted": aligned,
    }
    raw = {k: generate(model, tok, held, t) for k, t in variants.items()}
    assert raw["native"] == raw["self"]
    previous = json.loads((RESULTS / "native.json").read_text())["trials"]
    replay = sum(
        list(rec[:2]) != previous[r["id"]]["original"]
        for rec, r in zip(raw["native"], held)
    )
    folder = RESULTS / "injection"
    folder.mkdir(parents=True, exist_ok=True)
    trial = []
    for i, r in enumerate(held):
        for k in variants:
            em, f1, n, contains, _ = raw[k][i]
            trial.append(
                {
                    "id": r["id"],
                    "wrong_query_id": held[wrong[i]]["id"],
                    "condition": k,
                    "em": em,
                    "f1": f1,
                    "words": n,
                    "contains": contains,
                }
            )
    with (folder / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(trial)
    torch.save(
        {k: [v[-1] for v in rr] for k, rr in raw.items()}, WORK / "injection_outputs.pt"
    )
    titles = [r["title"] for r in held]
    result = {
        "train": len(train),
        "held": len(h),
        "articles": len(set(titles)),
        "native_score_differences_from_original": replay,
        "blocks": [42, 16],
        "pc": 256,
        "donor_variance": x.variance,
        "recipient_variance": y.variance,
    }
    for j, metric in enumerate(("em", "f1", "words", "contains")):
        v = {k: np.array([r[j] for r in rr], dtype=float) for k, rr in raw.items()}
        result[metric] = {
            "mean": {k: float(a.mean()) for k, a in v.items()},
            "paired": {
                f"fitted_minus_{k}": intervals(v["fitted"] - a, titles)
                for k, a in v.items()
                if k != "fitted"
            },
        }
    save(folder / "summary.json", result)
    print(result["f1"], flush=True)


if __name__ == "__main__":
    main()
