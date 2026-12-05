"""Secondary probes at validation-selected layers."""

import hashlib
import json
import random
import sys
from collections import defaultdict

import numpy as np
from study import LM, RESULTS, WORK, match, normalized, save, tokenize
from transfer import Coordinates, Study, correspondence, rotation


def selected(st):
    choice = json.loads((RESULTS / f"{st.tag}_design.json").read_text())["selected"]
    return st.ddepth.index(choice[0]), st.rdepth.index(choice[1])


def setup(st, train=None):
    a, b = selected(st)
    train = st.train if train is None else train
    x = Coordinates(st.dk, train, a, st.k)
    y = Coordinates(st.rk, train, b, st.k)
    r = rotation(x, y)
    s = rotation(x, y, correspondence(st.rows, train, 42))
    return a, b, x, y, r, s


def more_rows(lm, extra):
    ids, pos = tokenize(lm.tok, extra)
    start = len(lm.inputs)
    lm.inputs.extend(ids)
    lm.pos.extend(pos)
    return list(range(start, start + len(ids)))


def rescue_and_cross(st):
    rows = st.rows
    _a, b, x, y, r, s = setup(st)
    layer = st.rdepth[b]
    n = json.loads((WORK / f"native_{st.r}.json").read_text())
    d = json.loads((WORK / f"native_{st.d}.json").read_text())
    pool = defaultdict(list)
    for i in st.train:
        pool[rows[i]["rel"]].append(i)
    misses = []
    extra = []
    for i, rr in enumerate(rows):
        if (
            rr["split"] != "test"
            or not d.get(str(i), {}).get("hit")
            or str(i) not in n
            or n[str(i)]["hit"]
        ):
            continue
        seen = {normalized(rr["answer"])}
        demos = []
        for j in pool[rr["rel"]]:
            val = normalized(rows[j]["answer"])
            if val in seen:
                continue
            seen.add(val)
            demos.append(rows[j]["prompt"] + " " + rows[j]["answer"] + ".")
            if len(demos) == 3:
                break
        if len(demos) != 3:
            continue
        prefix = "\n".join(demos) + "\n"
        misses.append(i)
        extra.append(
            {
                **rr,
                "prompt": prefix + rr["prompt"],
                "start": len(prefix) + rr["start"],
                "end": len(prefix) + rr["end"],
            }
        )
    few = more_rows(st.lm, extra)
    answers = [rows[i]["answer"] for i in misses]
    verified = st.lm.generate(few, answers)
    direct = st.lm.generate(misses, answers)
    ids = [i for i, v, z in zip(misses, verified, direct) if v["hit"] and not z["hit"]]
    out = {}
    for label, R in (("fit", r), ("shuffle", s)):
        out[label] = st.lm.generate(
            ids,
            [rows[i]["answer"] for i in ids],
            vectors=y.restore(x.project(ids) @ R),
            depth=layer,
        )
    result = {
        "screened_misses": sum(
            rows[int(i)]["split"] == "test" and v["hit"] and i in n and not n[i]["hit"]
            for i, v in d.items()
        ),
        "with_three_distinct_demos": len(misses),
        "verified": len(ids),
        "cases": [
            dict(case=rows[i]["case"], **{k: v[j]["hit"] for k, v in out.items()})
            for j, i in enumerate(ids)
        ],
    }
    save(RESULTS / f"rescue_{st.tag}.json", result)
    test = [i for i in st.ids if rows[i]["split"] == "test"]
    bysubject = defaultdict(list)
    for i in test:
        bysubject[normalized(rows[i]["subject"])].append(i)
    cases = []
    for i in test:
        for j in bysubject[normalized(rows[i]["subject"])]:
            if (
                rows[i]["rel"] == rows[j]["rel"]
                or rows[i]["answer"] == rows[j]["answer"]
                or rows[i]["start"] <= 5
            ):
                continue
            candidates = [
                k
                for k in test
                if rows[k]["rel"] == rows[j]["rel"]
                and rows[k]["subject"] != rows[j]["subject"]
                and rows[k]["answer"] not in (rows[i]["answer"], rows[j]["answer"])
            ]
            if not candidates:
                continue
            k = random.Random(42 + j).choice(candidates)
            data = {
                "donor_prompt": rows[i]["prompt"],
                "recipient_prompt": rows[k]["prompt"],
                "wanted": rows[j]["answer"],
                "donor_relation_answer": rows[i]["answer"],
            }
            for label, key, R in (("same", j, r), ("cross", i, r), ("shuffle", i, s)):
                output = st.lm.generate(
                    [k], depth=layer, vectors=y.restore(x.project([key]) @ R), raw=True
                )[0]
                data[label] = output
            cases.append(data)
    save(RESULTS / f"natural_cross_{st.tag}.json", cases)


def geography(d, r):
    st = Study(d, r)
    raw = (WORK / "countries.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "c48c0d479fc71799c8f5b1b1a6eee4a4a6a86f626c29b9db62b542bf1b8d8741"
    )
    countries = [
        c
        for c in json.loads(raw)
        if c["independent"] and len(c["capital"]) == len(c["languages"]) == 1
    ]
    aliases = set()
    rows = []
    for country in countries:
        subject = country["name"]["common"]
        names = [subject, country["name"]["official"], *country["altSpellings"]]
        for name in country["translations"].values():
            names.extend(name.values())
        aliases.update(map(normalized, names))
        for stem, answer in [
            ("The capital of ", country["capital"][0]),
            ("The official language of ", next(iter(country["languages"].values()))),
        ]:
            rows.append(
                {
                    "subject": subject,
                    "prompt": stem + subject + " is",
                    "answer": answer,
                    "start": len(stem),
                    "end": len(stem) + len(subject),
                }
            )
    train = [i for i in st.train if normalized(st.rows[i]["subject"]) not in aliases]
    a, b, x, y, R, S = setup(st, train)
    donor = LM(d, rows)
    did = list(range(len(rows)))
    dk = np.empty((len(rows), 4, donor.width), np.float16)
    dout = donor.generate(did, [row["answer"] for row in rows], capture=dk)
    del donor
    # Use the recipient's existing model while capturing only this challenge's keys.
    original_inputs, original_pos = st.lm.inputs, st.lm.pos
    st.lm.inputs, st.lm.pos = tokenize(st.lm.tok, rows)
    rk = np.empty((len(rows), 4, st.lm.width), np.float16)
    rout = st.lm.generate(did, [row["answer"] for row in rows], capture=rk)
    common = [
        i
        for i in range(0, len(rows), 2)
        if all(dout[j]["hit"] and rout[j]["hit"] for j in (i, i + 1))
    ]
    rng = random.Random(42)
    rng.shuffle(common)
    pair = []
    while common:
        i = common.pop()
        matchpos = next(
            (
                n
                for n, j in enumerate(common)
                if rows[j + 1]["answer"] != rows[i + 1]["answer"]
                and rows[j]["answer"] != rows[i]["answer"]
            ),
            None,
        )
        if matchpos is not None:
            pair.append((i, common.pop(matchpos)))
    cases = []
    for target_relation in (0, 1):
        for i, j in pair:
            ds, dc = i + target_relation, i + 1 - target_relation
            ri = j + target_relation
            data = {
                "donor": rows[i]["subject"],
                "recipient": rows[j]["subject"],
                "relation": ("capital", "language")[target_relation],
                "wanted": rows[ds]["answer"],
                "intrusion": rows[dc]["answer"],
            }
            for label, key, matrix in (
                ("same", ds, R),
                ("cross", dc, R),
                ("shuffled_cross", dc, S),
                ("self", ds, None),
            ):
                vector = (
                    rk[[key], b]
                    if matrix is None
                    else y.restore(
                        ((dk[[key], a].astype(np.float32) - x.mean) @ x.basis) @ matrix
                    )
                )
                output = st.lm.generate(
                    [ri], depth=st.rdepth[b], vectors=vector, raw=True
                )[0]
                data[label] = {
                    "text": output,
                    "wanted": match(output, data["wanted"], True),
                    "intrusion": match(output, data["intrusion"], True),
                }
            cases.append(data)
    st.lm.inputs, st.lm.pos = original_inputs, original_pos
    save(
        RESULTS / f"geography_{st.tag}.json",
        {
            "candidates": len(countries),
            "known_both_relations": sum(
                all(dout[j]["hit"] and rout[j]["hit"] for j in (i, i + 1))
                for i in range(0, len(rows), 2)
            ),
            "training_after_alias_removal": len(train),
            "cases": cases,
        },
    )


if __name__ == "__main__":
    mode, d, r = sys.argv[1:]
    if mode == "geo":
        geography(d, r)
    else:
        rescue_and_cross(Study(d, r))
