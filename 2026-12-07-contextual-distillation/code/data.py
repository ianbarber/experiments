"""Pin SQuAD and sample one short-answer question per passage."""

import argparse
import hashlib
import json
import os
import random
import re
import string
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

ENTRY = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("CONTEXT_WORK", ENTRY / ".work")).resolve()
WEIGHTS = Path(os.environ.get("PLATO_WEIGHTS", WORK / "weights")).resolve()
RESULTS = ENTRY / "results"
REV = "7b6d24c440a36b6815f21b70d25016731768db1f"


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    out = []
    seen_p, seen_q, train_titles = set(), set(), set()
    for split, n in [("train", 788), ("validation", 256)]:
        path = WORK / (split + ".parquet")
        if not path.exists():
            url = f"https://huggingface.co/datasets/rajpurkar/squad/resolve/{REV}/plain_text/{split}-00000-of-00001.parquet"
            with urlopen(url, timeout=90) as response:
                path.write_bytes(response.read())
        rows = pq.read_table(path).to_pylist()
        random.Random(42).shuffle(rows)
        counts = Counter()
        for r in rows:
            context, question, title = r["context"], r["question"], r["title"]
            if not (
                35 <= len(context.split()) <= 90 and 4 <= len(question.split()) <= 20
            ):
                continue
            if any(len(a.split()) > 6 or len(a) > 40 for a in r["answers"]["text"]):
                continue
            if (
                context in seen_p
                or question.casefold() in seen_q
                or counts[title] >= 9
                or (split == "validation" and title in train_titles)
            ):
                continue
            seen_p.add(context)
            seen_q.add(question.casefold())
            if split == "train":
                train_titles.add(title)
            which = (
                ("pilot" if sum(counts.values()) < 20 else "train")
                if split == "train"
                else "test"
            )
            out.append(
                {
                    "id": r["id"],
                    "title": title,
                    "context": context,
                    "question": question,
                    "refs": r["answers"]["text"],
                    "split": which,
                }
            )
            counts[title] += 1
            if sum(counts.values()) == n:
                break
        assert sum(counts.values()) == n
    save(WORK / "rows.json", out)
    save(
        RESULTS / "selection.json",
        [
            {
                "id": r["id"],
                "split": r["split"],
                "article": hashlib.sha256(r["title"].encode()).hexdigest()[:12],
            }
            for r in out
        ],
    )


def prompt(row, alt=False):
    if alt:
        return f"Read this excerpt and respond briefly.\n{row['context']}\n\n{row['question']}\nShort response:"
    return f"Answer with a short span from the passage.\nPassage: {row['context']}\nQuestion: {row['question']}\nAnswer:"


def words(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def scores(answer, references):
    a = words(answer)
    em, f1 = 0, 0
    for ref in references:
        b = words(ref)
        common = sum((Counter(a) & Counter(b)).values())
        em = max(em, int(a == b))
        f1 = max(f1, 2 * common / (len(a) + len(b)) if a and b else float(a == b))
    return em, f1


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    prepare()
