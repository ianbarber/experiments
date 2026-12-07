"""Ask if a static change to a short suffix moves LFM toward its true-story state."""

import argparse
import csv
import json
import random
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from discovery import OUT, batches, build_tables, evaluate, forward, replace_rows
from discovery_data import samples
from transformers import AutoModelForCausalLM, AutoTokenizer

DEPTHS = (6, 12, 18, 24)


def make_views(rows):
    rng = random.Random(2026)
    full = []
    short = []
    foil = []
    peers = {}
    for r in rows:
        n = len(r[1]) - 8
        if n <= 0:
            continue
        donors = [
            p for p in rows if p[0] != r[0] and len(p[1]) >= n and p[1][:n] != r[1][:n]
        ]
        if not donors:
            continue
        donor = rng.choice(donors)
        full.append(r)
        short.append((r[0], r[1][-8:], *r[2:]))
        foil.append((r[0], donor[1][:n] + r[1][-8:], *r[2:]))
        peers[r[0]] = donor[0]
    return full, short, foil, peers


def measure(model, head, table, rows):
    scores = {}
    states = {}
    for batch in batches(rows, 24):
        pos = torch.tensor([len(r[1]) - 1 for r in batch], device="cuda")
        at = torch.arange(len(batch), device="cuda")
        hs = {}
        with ExitStack() as stack:
            for k in DEPTHS:

                def hook(mod, args, out, k=k, hs=hs, at=at, pos=pos):
                    hs[k] = out[at, pos].detach().cpu().float()

                stack.callback(
                    model.model.layers[k - 1].register_forward_hook(hook).remove
                )
            _, _, lp, _, correct = forward(model, table, head, batch, "LAMBADA")
        for j, (r, hit, l) in enumerate(zip(batch, correct.tolist(), lp.tolist())):
            scores[r[0]] = (hit, l)
            states[r[0]] = torch.stack([hs[k][j] for k in DEPTHS])
    values = torch.stack([states[r[0]] for r in rows])
    return scores, F.normalize(values, dim=-1)


def story_checks(model, rows, short, short_score):
    """Check the truncated baseline and describe the full-context mean control."""
    stock_correct = 0
    disagreements = 0
    for batch in batches(short, 24):
        ids = torch.tensor([r[1] for r in batch], device="cuda")
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        for r, pred in zip(batch, logits[:, -1].argmax(1).tolist()):
            hit = pred == r[3]
            stock_correct += hit
            disagreements += hit != short_score[r[0]][0]
    with (OUT / "LAMBADA.csv").open() as f:
        scores = {
            (r["id"], r["condition"]): float(r["correct"]) for r in csv.DictReader(f)
        }
    groups = {}
    for name, seen in (("gold_token_seen", True), ("gold_token_unseen", False)):
        pairs = [
            (scores[r[0], "native"], scores[r[0], "mean_matched"])
            for r in rows
            if (r[3] in r[1]) == seen
        ]
        groups[name] = {
            "n": len(pairs),
            "gained": sum(b > a for a, b in pairs),
            "lost": sum(b < a for a, b in pairs),
        }
    checks = {
        "short_n": len(short),
        "stock_correct": stock_correct,
        "stock_disagreements_on_correctness": disagreements,
        "full_context": groups,
    }
    (OUT / "story_checks.json").write_text(json.dumps(checks, indent=2) + "\n")


@torch.inference_mode()
def run(lfm, scratch):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(lfm, local_files_only=True)
    data, _ = samples(tok, scratch)
    model = AutoModelForCausalLM.from_pretrained(
        lfm, local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    base = model.get_input_embeddings().weight
    head = base.float()
    _, full_table, shuffled, _, mean = build_tables(lfm, scratch, base)
    ranked = json.loads((OUT / "selections.json").read_text())["tasks"]
    count = len(ranked["BLiMP"]["selected"])
    fr = [r["id"] for r in ranked["BLiMP"]["frequency"][:count]]
    score = evaluate(
        model, head, replace_rows(base, full_table, fr), data["BLiMP"][1], "BLiMP"
    )
    with (OUT / "grammar_frequency.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "correct", "logp"])
        w.writerows([k, *s[:2]] for k, s in score.items())
    full, short, foil, peers = make_views(data["LAMBADA"][1])
    true_score, true = measure(model, head, base, full)
    foil_score, wrong = measure(model, head, base, foil)
    short_score, native = measure(model, head, base, short)
    story_checks(model, data["LAMBADA"][1], short, short_score)
    all_scores = {
        "full_true": true_score,
        "full_foil": foil_score,
        "short_native": short_score,
    }
    out = []
    sel = [r["id"] for r in ranked["LAMBADA"]["selected"]]
    for name, table in [
        ("kimi", full_table),
        ("shuffled", shuffled),
        ("mean", mean),
        ("selected", replace_rows(base, full_table, sel)),
    ]:
        scores, state = measure(model, head, table, short)
        all_scores["short_" + name] = scores
        change = state - native
        toward = (change * true).sum(-1).numpy()
        toward_foil = (change * wrong).sum(-1).numpy()
        for j, r in enumerate(short):
            for d, k in enumerate(DEPTHS):
                out.append(
                    [r[0], k, name, float(toward[j, d]), float(toward_foil[j, d])]
                )
    with (OUT / "context_geometry.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "block", "edit", "gain_true", "gain_foil"])
        w.writerows(out)
    with (OUT / "context_answers.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "foil_donor_id", "condition", "correct", "logp"])
        for name, values in all_scores.items():
            w.writerows([k, peers[k], name, *v] for k, v in values.items())
    print("matched stories", len(full), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lfm", type=Path)
    p.add_argument("scratch", type=Path)
    args = p.parse_args()
    run(args.lfm, args.scratch)
