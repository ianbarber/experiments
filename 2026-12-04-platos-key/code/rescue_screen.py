"""Full CounterFact screen without modifying the records that define the frozen maps."""

import argparse
import csv
import hashlib
import json
from collections import Counter

import numpy as np
from study import LM, RESULTS, WORK, normalized, readrows, save
from transfer import depths, overlap, pairs, training_ids

CACHE = WORK / "rescue27"
OUT = RESULTS / "rescue27"


def load(path):
    return json.loads(path.read_text())


def corpus():
    path = WORK / "counterfact.json"
    raw = path.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
    )
    cases = {c["case_id"]: c for c in json.loads(raw)}
    rows = readrows()
    count = len(rows)
    original = {r["case"] for r in rows}
    for case in sorted(cases.keys() - original):
        f = cases[case]["requested_rewrite"]
        pre, post = f["prompt"].split("{}")
        s = f["subject"]
        rows.append(
            {
                "case": case,
                "subject": s,
                "prompt": pre + s + post,
                "start": len(pre),
                "end": len(pre) + len(s),
                "answer": f["target_true"]["str"],
                "rel": f["relation_id"],
                "split": "duplicate",
            }
        )
    assert len(rows) == len(cases)
    return rows, count, cases


def frozen(rows, donor):
    design = load(RESULTS / f"{donor}_to_lfm_design.json")
    ids = overlap([donor, "lfm"])
    train = training_ids(rows, ids)
    val = pairs(rows, ids, "val", 42, 128)
    assert (len(ids), len(train), len(val)) == (
        design["common"],
        design["train"],
        design["val_n"],
    )
    assert dict(Counter(rows[i]["rel"] for i in train)) == design["train_relations"]
    assert design["pc"] == 256
    a, b = design["selected"]
    assert [a, b] == ([24, 3] if donor == "large" else [6, 3])

    def groups(ix):
        return {normalized(rows[i]["subject"]) for i in ix}

    return train, val, groups(train), groups([i for pair in val for i in pair]), a, b


def screen(name):
    rows, n, _ = corpus()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if name == "large":
        ids = list(range(len(rows)))
    elif name == "lfm":
        ids = [
            int(i)
            for i, r in load(CACHE / "large.json").items()
            if int(i) < n and r["hit"]
        ]
    else:
        ids = load(CACHE / "eligible.json")
    lm = LM(name, rows)
    capture = None
    path = CACHE / f"{name}.json"
    done = load(path) if path.exists() else {}
    if name != "lfm":
        layer = 24 if name == "large" else 6
        assert layer in depths(name)
        lm.depths = [layer]
        key_path = CACHE / f"{name}.npy"
        if done and not key_path.exists():
            raise ValueError("Missing keys for saved decisions")
        capture = np.lib.format.open_memmap(
            key_path,
            mode="r+" if key_path.exists() else "w+",
            dtype=np.float16,
            shape=(len(rows), 1, lm.width),
        )
    for k in range(0, len(ids), 512):
        part = [i for i in ids[k : k + 512] if str(i) not in done]
        if not part:
            continue
        out = lm.generate(part, [rows[i]["answer"] for i in part], capture=capture)
        for i, result in zip(part, out):
            done[str(i)] = {"hit": bool(result["hit"]), "valid": lm.pos[i] >= 0}
        if capture is not None:
            capture.flush()
        save(path, done)
        print(name, len(done), "/", len(ids), flush=True)
    assert set(map(int, done)) == set(ids)


def eligibility():
    rows, n, _ = corpus()
    large = load(CACHE / "large.json")
    native = load(CACHE / "lfm.json")
    _, _, landmarks, validation, _, _ = frozen(rows, "large")
    stages = {}

    def keep(label, population, test):
        out = [i for i in population if test(i)]
        stages[label] = {
            "facts": len(out),
            "subject_groups": len({normalized(rows[i]["subject"]) for i in out}),
            "original_test": sum(rows[i]["split"] == "test" for i in out),
        }
        return out

    ids = keep("raw_screened", range(len(rows)), lambda i: str(i) in large)
    ids = keep("distinct_facts", ids, lambda i: i < n)
    ids = keep("donor_correct", ids, lambda i: large[str(i)]["hit"])
    ids = keep("recipient_replay_miss", ids, lambda i: not native[str(i)]["hit"])
    ids = keep(
        "both_subject_spans_valid",
        ids,
        lambda i: large[str(i)]["valid"] and native[str(i)]["valid"],
    )
    ids = keep(
        "no_landmark_subject",
        ids,
        lambda i: normalized(rows[i]["subject"]) not in landmarks,
    )
    ids = keep(
        "no_validation_swap_subject",
        ids,
        lambda i: normalized(rows[i]["subject"]) not in validation,
    )
    save(CACHE / "eligible.json", ids)
    stages["raw_donor_hits_including_duplicates"] = sum(
        r["hit"] for r in large.values()
    )
    save(OUT / "screening.json", stages)
    eligible = set(ids)
    with (OUT / "screen.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "case",
                "split",
                "donor_hit",
                "donor_span",
                "recipient_hit",
                "recipient_span",
                "landmark_subject",
                "validation_subject",
                "eligible",
            ]
        )
        for i, r in enumerate(rows):
            subject = normalized(r["subject"])
            donor = large[str(i)]
            recipient = native.get(str(i))
            w.writerow(
                [
                    r["case"],
                    r["split"],
                    int(donor["hit"]),
                    int(donor["valid"]),
                    int(recipient["hit"]) if recipient is not None else "",
                    int(recipient["valid"]) if recipient is not None else "",
                    int(subject in landmarks),
                    int(subject in validation),
                    int(i in eligible),
                ]
            )
    print(stages, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["large", "lfm", "eligibility", "qwen"])
    opt = p.parse_args()
    if opt.step == "eligibility":
        eligibility()
    else:
        screen(opt.step)
