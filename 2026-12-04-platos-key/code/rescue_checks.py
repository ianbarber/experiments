"""Pre-intervention, recipient-only checks for every eligible fact."""

import csv
import random
from collections import defaultdict

import numpy as np
import torch
from probes import more_rows
from rescue_screen import CACHE, OUT, corpus, frozen, load
from study import LM, normalized


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def demos(rows, target, pool):
    names = {normalized(target["subject"])}
    gold = normalized(target["answer"])
    answers = {gold}
    found = []
    for need_unique_answer in [True, False]:
        for i in pool:
            subj, ans = normalized(rows[i]["subject"]), normalized(rows[i]["answer"])
            if subj in names or ans == gold or (need_unique_answer and ans in answers):
                continue
            found.append(i)
            names.add(subj)
            answers.add(ans)
            if len(found) == 3:
                return found
    raise ValueError("No three valid demonstrations")


def candidates(labels, gold, case):
    others = sorted(labels.keys() - {normalized(gold)})
    rng = random.Random(42 + case)
    sample = rng.sample(others, min(len(others), 49))
    return [gold] + [labels[a] for a in sample]


@torch.inference_mode()
def rank_answers(lm, ids, options):
    """Exact summed autoregressive log probability, reusing candidate-token prefixes."""
    result = []
    for start in range(0, len(ids), 128):
        paths = defaultdict(set)
        candidates = options[start : start + 128]
        indices = ids[start : start + 128]
        for i, choices in zip(indices, candidates):
            for seq in choices:
                for pos, tok in enumerate(seq):
                    paths[i, seq[:pos]].add(tok)
        ordered = sorted(paths, key=lambda key: len(lm.inputs[key[0]]) + len(key[1]))
        lp = {}
        for off in range(0, len(ordered), lm.batch):
            part = ordered[off : off + lm.batch]
            seqs = [lm.inputs[i] + list(prefix) for i, prefix in part]
            end = torch.tensor([len(s) - 1 for s in seqs], device="cuda")
            width = max(map(len, seqs))
            tokens = torch.tensor(
                [s + [0] * (width - len(s)) for s in seqs], device="cuda"
            )
            state = lm.body(input_ids=tokens, use_cache=False).last_hidden_state
            last = state[torch.arange(len(part), device="cuda"), end]
            logits = lm.model.lm_head(last).float().log_softmax(dim=-1)
            which = [(j, t) for j, key in enumerate(part) for t in sorted(paths[key])]
            values = logits[[p[0] for p in which], [p[1] for p in which]].tolist()
            for (j, t), v in zip(which, values):
                lp[part[j], t] = v
        for i, choices in zip(indices, candidates):
            scores = [
                sum(lp[(i, seq[:p]), t] for p, t in enumerate(seq)) for seq in choices
            ]
            # Conservative tie policy: tied best does not pass.
            result.append(1 + sum(x >= scores[0] for x in scores[1:]))
    return result


def main():
    rows, n, raw = corpus()
    ids = load(CACHE / "eligible.json")
    train, *_ = frozen(rows, "large")
    byrel = defaultdict(list)
    labels = defaultdict(dict)
    for i in train + [j for j in range(n) if rows[j]["split"] == "train"]:
        byrel[rows[i]["rel"]].append(i)
    for r in rows[:n]:
        labels[r["rel"]].setdefault(normalized(r["answer"]), r["answer"])
    lm = LM("lfm", rows)
    shots, paras, details, options = [], [], [], []
    vocab = {}
    for i in ids:
        r = rows[i]
        demo = demos(rows, r, byrel[r["rel"]])
        prefix = (
            "\n".join(rows[j]["prompt"] + " " + rows[j]["answer"] + "." for j in demo)
            + "\n"
        )
        shots.append(
            {
                **r,
                "prompt": prefix + r["prompt"],
                "start": len(prefix) + r["start"],
                "end": len(prefix) + r["end"],
            }
        )
        para = raw[r["case"]]["paraphrase_prompts"][0]
        # Only free generation uses the paraphrase; no subject-state patch is made there.
        paras.append({**r, "prompt": para, "start": 0, "end": 0})
        choices = candidates(labels[r["rel"]], r["answer"], r["case"])
        for word in choices:
            if word not in vocab:
                vocab[word] = tuple(lm.tok.encode(" " + word, add_special_tokens=False))
        options.append([vocab[word] for word in choices])
        assert all(options[-1]) and len(set(options[-1])) == len(choices)
        details.append(
            {
                "case": r["case"],
                "demo_cases": " ".join(str(rows[j]["case"]) for j in demo),
                "candidate_count": len(choices),
            }
        )
    few_ids = more_rows(lm, shots)
    para_ids = more_rows(lm, paras)
    assert all(lm.pos[i] >= 0 for i in few_ids)
    answers = [rows[i]["answer"] for i in ids]
    lm.depths = [3]
    ceiling = np.lib.format.open_memmap(
        CACHE / "ceiling.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(lm.inputs), 1, lm.width),
    )
    few = lm.generate(few_ids, answers, capture=ceiling)
    ceiling.flush()
    print("three-shot done", flush=True)
    para = lm.generate(para_ids, answers)
    print("paraphrase done", flush=True)
    ranks = rank_answers(lm, ids, options)
    for row, f, p, rank in zip(details, few, para, ranks):
        row.update(
            three_shot=int(f["hit"]),
            paraphrase=int(p["hit"]),
            rank=rank,
            rank_first=int(rank == 1),
            dark=int(f["hit"] or p["hit"] or rank == 1),
        )
    write_csv(OUT / "checks.csv", details)
    np.save(CACHE / "ceiling_slots.npy", np.asarray(few_ids))
    print("locked strata", len(ids), sum(row["dark"] for row in details), flush=True)


if __name__ == "__main__":
    main()
