"""Fit and test the original rescue intervention using only ordinary narrative landmarks."""

import argparse
import csv
import hashlib
import random
import re
import zipfile
from urllib.request import urlopen

import numpy as np
import torch
from rescue_analysis import bootstrap, panel
from rescue_patch import coordinate_pair, global_permutation, project
from rescue_screen import CACHE, OUT, corpus, load
from study import LM, RESULTS, WORK, normalized, save
from transfer import Coordinates, correspondence, rotation

SCRATCH = WORK / "plain_prose"
DEST = RESULTS / "plain_prose"
URL = "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip"
DIGEST = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
BOOKS = (
    "austen-emma",
    "austen-persuasion",
    "austen-sense",
    "bryant-stories",
    "burgess-busterbrown",
    "chesterton-ball",
    "chesterton-brown",
    "edgeworth-parents",
    "melville-moby_dick",
)
HOLD = ("carroll-alice", "chesterton-thursday")
N = 1121


def words(s):
    return re.findall(r"\w+|[^\w\s]", normalized(s))


def barred(trie, s):
    token = words(s)
    for j in range(len(token)):
        node = trie
        for t in token[j:]:
            if t not in node:
                break
            node = node[t]
            if "" in node:
                return True
    return False


def landmarks():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    path = SCRATCH / "gutenberg.zip"
    if not path.exists():
        with urlopen(URL, timeout=90) as resp:
            path.write_bytes(resp.read())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    rows, n, _ = corpus()
    trie = {}
    for s in {r[k] for r in rows[:n] for k in ("subject", "answer")}:
        node = trie
        for token in words(s):
            node = node.setdefault(token, {})
        node[""] = True
    used = set()
    results = []
    with zipfile.ZipFile(path) as books:
        for split, names, count in [("fit", BOOKS, N), ("held", HOLD, 256)]:
            rng = random.Random(42)
            paragraphs = []
            for name in names:
                body = books.read("gutenberg/" + name + ".txt").decode("latin1")
                paragraphs.extend(
                    (name, i, " ".join(s.split()))
                    for i, s in enumerate(re.split(r"\n\s*\n", body.replace("\r", "")))
                    if s.strip()
                )
            rng.shuffle(paragraphs)
            picked = 0
            for book, idx, p in paragraphs:
                tokens = list(re.finditer(r"\b[A-Za-z]+\b", p))
                ends = [
                    j
                    for j, m in enumerate(tokens)
                    if j >= 8 and len(m[0]) >= 3 and m[0].casefold() not in used
                ]
                if not ends:
                    continue
                end = rng.choice(ends)
                start = max(0, end - rng.randint(8, 32))
                l, r = tokens[start].start(), tokens[end].end()
                text = p[l:r]
                if barred(trie, text):
                    continue
                used.add(tokens[end][0].casefold())
                results.append(
                    {
                        "split": split,
                        "book": book,
                        "paragraph": idx,
                        "start": l,
                        "end": r,
                        "sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "text": text,
                    }
                )
                picked += 1
                if picked == count:
                    break
            assert picked == count
    save(
        DEST / "anchors.json",
        [{k: v for k, v in r.items() if k != "text"} for r in results],
    )
    return results


@torch.inference_mode()
def extract(name):
    rows = landmarks()
    lm = LM(name, [])
    seq = lm.tok(
        [r["text"] for r in rows], add_special_tokens=False, return_offsets_mapping=True
    )
    assert all(off[-1][1] == len(r["text"]) for r, off in zip(rows, seq.offset_mapping))
    ordered = sorted(range(len(rows)), key=lambda i: len(seq.input_ids[i]))
    result = np.empty((len(rows), 1, lm.width), np.float16)
    layer = 24 if name == "large" else 3
    for start in range(0, len(rows), lm.batch):
        ix = ordered[start : start + lm.batch]
        ss = [seq.input_ids[i] for i in ix]
        ends = torch.tensor([len(s) - 1 for s in ss], device="cuda")
        data = torch.tensor(
            [s + [0] * (max(map(len, ss)) - len(s)) for s in ss], device="cuda"
        )

        def record(mod, args, out, ix=ix, ends=ends):
            result[ix, 0] = (
                out[torch.arange(len(ix), device="cuda"), ends].float().cpu().numpy()
            )

        hook = lm.layers[layer - 1].register_forward_hook(record)
        try:
            lm.body(input_ids=data, use_cache=False)
        finally:
            hook.remove()
    np.save(SCRATCH / (name + ".npy"), result)


def centered_cos(pred, true, mean):
    a = pred - mean
    b = true - mean
    return float(
        np.mean(
            (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        )
    )


def rescue():
    anchors = load(DEST / "anchors.json")
    xx, yy = [np.load(SCRATCH / (m + ".npy"), mmap_mode="r") for m in ("large", "lfm")]
    train = list(range(N))
    test = list(range(N, len(anchors)))
    x, y = [Coordinates(v, train, 0, 256) for v in (xx, yy)]
    fit = rotation(x, y)
    shuffled = rotation(x, y, global_permutation(N))
    audit = {
        k: centered_cos(
            y.restore(x.project(test) @ a), yy[test, 0].astype(np.float32), y.mean
        )
        for k, a in (("fitted", fit), ("shuffled", shuffled))
    }
    save(
        DEST / "held_prose.json",
        {"fit_n": N, "held_n": len(test), "centered_cosine": audit},
    )
    rows, n, _ = corpus()
    ids = load(CACHE / "eligible.json")
    bycase = {r["case"]: i for i, r in enumerate(rows[:n])}
    with (OUT / "conditions.csv").open() as f:
        old = list(csv.DictReader(f))
    with (OUT / "checks.csv").open() as f:
        checks = {r["case"]: r for r in csv.DictReader(f)}
    assert [r["case"] for r in old] == [str(rows[i]["case"]) for i in ids]
    rec = [
        {
            **{k: r[k] for k in ("case", "group", "rel", "answer_seen")},
            "dark": checks[r["case"]]["dark"],
        }
        for r in old
    ]
    keys = np.load(CACHE / "large.npy", mmap_mode="r")
    tr, _, fx, fy, layer = coordinate_pair(rows, "large")
    native = LM("lfm", rows)
    allj = list(range(len(ids)))
    other = [j for j, r in enumerate(old) if r["different_answer_case"]]

    def apply(k, offsets, vec):
        for r in rec:
            r[k] = ""
        sampled = [ids[j] for j in offsets]
        hits = native.generate(
            sampled, [rows[i]["answer"] for i in sampled], vectors=vec, depth=layer
        )
        for j, value in zip(offsets, hits):
            rec[j][k] = str(int(value["hit"]))

    z = project(keys, ids, x)
    apply("fitted", allj, y.restore(z @ fit))
    apply("prose_shuffle", allj, y.restore(z @ shuffled))
    apply(
        "prose_wrong",
        other,
        y.restore(
            project(
                keys, [bycase[int(old[j]["different_answer_case"])] for j in other], x
            )
            @ fit
        ),
    )
    fz = project(keys, ids, fx)
    apply("fact_fit", allj, fy.restore(fz @ rotation(fx, fy)))
    apply(
        "fact_rel_shuffle",
        allj,
        fy.restore(fz @ rotation(fx, fy, correspondence(rows, tr, 42))),
    )
    apply(
        "fact_global",
        allj,
        fy.restore(fz @ rotation(fx, fy, global_permutation(len(tr)))),
    )
    replay = {
        k: sum(a[k] != b[orig] for a, b in zip(rec, old))
        for k, orig in (
            ("fact_fit", "fitted"),
            ("fact_rel_shuffle", "relation_shuffle"),
            ("fact_global", "global_shuffle"),
        )
    }
    save(DEST / "replay.json", replay)
    write("trials.csv", rec)
    controls = (
        "fitted",
        "prose_shuffle",
        "prose_wrong",
        "fact_fit",
        "fact_rel_shuffle",
        "fact_global",
    )
    out = []
    gains = {}
    for seen in ("1", "0"):
        for dark in ("all", "1", "0"):
            rr = [
                r
                for r in rec
                if r["answer_seen"] == seen and (dark == "all" or r["dark"] == dark)
            ]
            tag = (
                ("seen" if seen == "1" else "unseen")
                + "_"
                + {"all": "all", "1": "dark", "0": "absent"}[dark]
            )
            out.extend(panel(rr, tag, controls))
            # Compare the gain over each map's own shuffled correspondence.
            d = np.array(
                [
                    [
                        1,
                        int(r["fitted"])
                        - int(r["prose_shuffle"])
                        - int(r["fact_fit"])
                        + int(r["fact_global"]),
                    ]
                    for r in rr
                ]
            )
            boot = bootstrap(rr, d)
            print(
                tag,
                len(rr),
                [(k, sum(int(r[k]) for r in rr if r[k] != "")) for k in controls],
                flush=True,
            )
            gains[tag] = {
                "gain_difference_pp": 100 * float(d[:, 1].mean()),
                "ci95": np.quantile(
                    100 * boot[:, 1] / boot[:, 0], [0.025, 0.975]
                ).tolist(),
            }
    write("estimates.csv", out)
    save(DEST / "gain_difference.json", gains)


def write(fname, data):
    with (DEST / fname).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["large", "lfm", "rescue"])
    a = p.parse_args()
    if a.step == "rescue":
        rescue()
    else:
        extract(a.step)
