"""Prepare disjoint calibration and evaluation prefixes for token discovery."""

import hashlib
import json
import random
from urllib.request import urlopen

import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/"
GRAMMAR = (
    "distractor_agreement_relational_noun",
    "distractor_agreement_relative_clause",
    "irregular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_1",
)
TASKS = ("ARC", "LAMBADA", "BLiMP")


def fetch(directory):
    directory.mkdir(exist_ok=True, parents=True)
    urls = {
        "lambada.jsonl": "EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/data/lambada_test_en.jsonl",
        "arc_train.parquet": "allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/train-00000-of-00001.parquet",
    }
    for name in GRAMMAR:
        urls[name + ".parquet"] = (
            "nyu-mll/blimp/resolve/877fba0801ffb7cbd8c39c1ff314a46f053f6036/"
            + name
            + "/train-00000-of-00001.parquet"
        )
    for filename, url in urls.items():
        path = directory / filename
        if not path.exists():
            with urlopen(BASE + url, timeout=90) as stream:
                path.write_bytes(stream.read())
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in urls
    }


def encode(tok, strings):
    return tok(strings, add_special_tokens=False).input_ids


def arc(tok, path):
    rows = pq.read_table(path).to_pylist()
    prompts = []
    letters = [tok.encode(" " + v, add_special_tokens=False) for v in "ABCDEF"]
    assert all(len(x) == 1 for x in letters)
    for r in rows:
        options = r["choices"]["text"]
        prompts.append(
            "Question: "
            + r["question"]
            + "\n"
            + "\n".join(chr(65 + i) + ". " + v for i, v in enumerate(options))
            + "\nAnswer:"
        )
    return [
        (
            r["id"],
            ids,
            [v[0] for v in letters[: len(r["choices"]["text"])]],
            r["choices"]["label"].index(r["answerKey"]),
            "ARC",
        )
        for r, ids in zip(rows, encode(tok, prompts))
    ]


def samples(tok, scratch):
    d = scratch / "discovery"
    hashes = fetch(d)
    train = arc(tok, d / "arc_train.parquet")
    test = arc(tok, scratch / "ARC-Challenge.parquet")
    used = {tuple(r[1]) for r in test}
    rng = random.Random(42)
    rng.shuffle(train)
    calibration = []
    for r in train:
        if tuple(r[1]) not in used:
            calibration.append(r)
            used.add(tuple(r[1]))
        if len(calibration) == 256:
            break
    assert len(calibration) == 256 and len(test) == 1172
    data = {"ARC": (calibration, test)}
    ls = [json.loads(l)["text"] for l in (d / "lambada.jsonl").read_text().splitlines()]
    ends = encode(tok, ls)
    prefixes = encode(tok, [v.rsplit(" ", 1)[0] for v in ls])
    order = list(range(len(ls)))
    random.Random(42).shuffle(order)
    seen = set()
    rows = []
    for i in order:
        a, b = ends[i], prefixes[i]
        if not 1 <= len(b) <= 256 or a[:-1] != b or tuple(b) in seen:
            continue
        seen.add(tuple(b))
        rows.append((str(i), b, [], a[-1], "LAMBADA"))
    assert len(rows) >= 1280
    data["LAMBADA"] = (rows[:256], rows[256:1280])
    cal = []
    held = []
    seen = set()
    for name in GRAMMAR:
        raw = pq.read_table(d / (name + ".parquet")).to_pylist()
        random.Random(42).shuffle(raw)
        good = encode(tok, [r["sentence_good"] for r in raw])
        bad = encode(tok, [r["sentence_bad"] for r in raw])
        rows = []
        for r, a, b in zip(raw, good, bad):
            diff = [i for i, (v, w) in enumerate(zip(a, b)) if v != w]
            if len(a) != len(b) or len(diff) != 1 or not diff[0]:
                continue
            j = diff[0]
            prefix = tuple(a[:j])
            if prefix in seen:
                continue
            seen.add(prefix)
            rows.append(
                (name + "/" + str(r["pair_id"]), list(prefix), [a[j], b[j]], 0, name)
            )
            if len(rows) == 224:
                break
        assert len(rows) == 224
        cal.extend(rows[:64])
        held.extend(rows[64:])
    data["BLiMP"] = (cal, held)
    for cal, held in data.values():
        assert not ({tuple(r[1]) for r in cal} & {tuple(r[1]) for r in held})
        assert len({r[0] for r in cal + held}) == len(cal) + len(held)
    return data, hashes
