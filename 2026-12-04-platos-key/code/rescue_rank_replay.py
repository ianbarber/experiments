"""Numerical sensitivity of rank-based strata to full-sequence teacher forcing."""

import csv
from collections import defaultdict

import torch
from rescue_checks import candidates, write_csv
from rescue_screen import OUT, corpus
from study import LM, normalized


@torch.inference_mode()
def main():
    rows, n, _ = corpus()
    by_case = {r["case"]: i for i, r in enumerate(rows)}
    labels = defaultdict(dict)
    for r in rows[:n]:
        labels[r["rel"]].setdefault(normalized(r["answer"]), r["answer"])
    with (OUT / "checks.csv").open() as f:
        checks = list(csv.DictReader(f))
    lm = LM("lfm", rows)
    results = []
    for o in checks:
        idx = by_case[int(o["case"])]
        r = rows[idx]
        choices = candidates(labels[r["rel"]], r["answer"], r["case"])
        batch = lm.tok(
            [r["prompt"] + " " + c for c in choices], add_special_tokens=False
        ).input_ids
        p = len(lm.inputs[idx])
        assert all(src[:p] == lm.inputs[idx] for src in batch)
        width = max(map(len, batch))
        inp = torch.tensor([s + [0] * (width - len(s)) for s in batch], device="cuda")
        h = lm.body(input_ids=inp, use_cache=False).last_hidden_state
        logits = lm.model.lm_head(h[:, p - 1 : -1]).float().log_softmax(-1)
        lp = logits.gather(2, inp[:, p:, None]).squeeze(2)
        scores = [float(lp[j, : len(src) - p].sum()) for j, src in enumerate(batch)]
        rank = 1 + sum(x >= scores[0] for x in scores[1:])
        results.append(
            {
                "case": r["case"],
                "rank": rank,
                "gold_minus_best_other": scores[0] - max(scores[1:]),
            }
        )
    write_csv(OUT / "rank_replay.csv", results)


if __name__ == "__main__":
    main()
