"""Two full Procrustes completions, an answer-conditioned shuffle, and numerical checks."""

import json
import sys
from collections import defaultdict

import numpy as np
import torch
from probes import setup
from scipy import linalg
from study import LM, RESULTS, WORK, normalized, readrows, save
from transfer import Coordinates, Study, pairs, rotation, score


def sensitivity(d, r):
    st = Study(d, r)
    a, b, x, y, _, _ = setup(st)
    p = pairs(st.rows, st.ids, "test", 42, 512)
    donor = [i for i, j in p]
    rng = np.random.default_rng(42)
    groups = defaultdict(list)
    for j, i in enumerate(st.train):
        groups[st.rows[i]["rel"], normalized(st.rows[i]["answer"])].append(j)
    perm = np.arange(len(st.train))
    for v in groups.values():
        v = rng.permutation(v)
        perm[v] = np.roll(v, 1)
    shuffled = y.restore(x.project(donor) @ rotation(x, y, perm))
    measurements = {
        "same_answer_shuffle": score(st.lm, st.rows, p, shuffled, st.rdepth[b])
    }
    # All supported landmark dimensions, plus orthogonal completions on their complement.
    xx = Coordinates(st.dk, st.train, a, len(st.train))
    yy = Coordinates(st.rk, st.train, b, len(st.train))
    assert xx.rank == yy.rank
    sub = yy.restore(xx.project(donor) @ rotation(xx, yy))
    measurements["supported"] = score(st.lm, st.rows, p, sub, st.rdepth[b])
    xb = linalg.qr(xx.basis, mode="full")[0][:, xx.rank :]
    yb = linalg.qr(yy.basis, mode="full")[0][:, yy.rank :]
    scale = np.linalg.norm(yy.train) / np.linalg.norm(xx.train)
    leftover = (st.dk[donor, a].astype(np.float32) - xx.mean) @ xb
    for seed in (42, 43):
        rand = np.random.default_rng(seed)
        matrix = rand.normal(size=(xb.shape[1], yb.shape[1])).astype(np.float32)
        q, tri = linalg.qr(matrix)
        q *= np.sign(np.diag(tri))
        full = sub + scale * (leftover @ q) @ yb.T
        measurements[f"full_{seed}"] = score(st.lm, st.rows, p, full, st.rdepth[b])
    rescue = json.loads((RESULTS / f"rescue_{st.tag}.json").read_text())
    bycase = {row["case"]: i for i, row in enumerate(st.rows)}
    verified = [bycase[row["case"]] for row in rescue["cases"]]
    wrong = []
    for i in verified:
        pool = [
            j
            for j in st.ids
            if st.rows[j]["split"] == "test"
            and st.rows[j]["rel"] == st.rows[i]["rel"]
            and st.rows[j]["answer"] != st.rows[i]["answer"]
            and st.rows[j]["subject"] != st.rows[i]["subject"]
        ]
        if pool:
            wrong.append((i, int(np.random.default_rng(42 + i).choice(pool))))
    meankeys = np.repeat(y.mean[None, :], len(verified), axis=0)
    meanout = st.lm.generate(
        verified,
        [st.rows[i]["answer"] for i in verified],
        depth=st.rdepth[b],
        vectors=meankeys,
    )
    wrongkeys = y.restore(x.project([j for i, j in wrong]) @ rotation(x, y))
    wrongout = st.lm.generate(
        [i for i, j in wrong],
        [st.rows[i]["answer"] for i, j in wrong],
        depth=st.rdepth[b],
        vectors=wrongkeys,
    )
    lookup = {st.rows[i]["case"]: o["hit"] for (i, j), o in zip(wrong, wrongout)}
    save(
        RESULTS / f"rescue_controls_{st.tag}.json",
        [
            dict(**row, mean_key=v["hit"], wrong_subject=lookup.get(row["case"]))
            for row, v in zip(rescue["cases"], meanout)
        ],
    )
    obj = {
        "train": len(st.train),
        "rank": xx.rank,
        "unchanged_training_pairs": int(np.sum(perm == np.arange(len(perm)))),
        "fixed_layers": [st.ddepth[a], st.rdepth[b]],
        "cases": [
            dict(
                donor=st.rows[i]["case"],
                recipient=st.rows[j]["case"],
                rel=st.rows[i]["rel"],
                **{k: v[n]["hit"] for k, v in measurements.items()},
            )
            for n, (i, j) in enumerate(p)
        ],
    }
    save(RESULTS / f"sensitivity_{st.tag}.json", obj)


@torch.inference_mode()
def audit(name):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    standard = q.torch_chunk_gated_delta_rule
    rows = readrows()
    lm = LM(name, rows)
    pilot = json.loads((WORK / "pilot_ids.json").read_text())
    replay = (
        [i for i, r in enumerate(rows) if r["case"] == 4331] if name == "qwen" else []
    )
    audit = []
    for i in pilot[:8] + replay:
        ids = lm.inputs[i]
        greedy = []
        for step in range(3):
            greedy.extend(lm.forward([ids + greedy]))
        inp = torch.tensor([ids], device="cuda")
        out = lm.model.generate(
            inp,
            attention_mask=torch.ones_like(inp),
            do_sample=False,
            use_cache=True,
            max_new_tokens=3,
            pad_token_id=lm.tok.eos_token_id,
        )
        cached = out[0, len(ids) :].tolist()
        expected = greedy[: len(cached)]
        if name == "qwen":
            fused = q.torch_chunk_gated_delta_rule
            q.torch_chunk_gated_delta_rule = standard
            try:
                ref = lm.forward([ids])[0]
            finally:
                q.torch_chunk_gated_delta_rule = fused
        audit.append(
            {
                "case": rows[i]["case"],
                "candidate": lm.tok.decode(greedy),
                "cached": lm.tok.decode(cached),
                "cache_equal": cached == expected,
                **(
                    {"stock_first_token_equal": ref == greedy[0]}
                    if name == "qwen"
                    else {}
                ),
            }
        )
    save(WORK / f"audit_raw_{name}.json", audit)
    save(
        RESULTS / f"audit_{name}.json",
        [
            {k: v for k, v in row.items() if k not in ("candidate", "cached")}
            for row in audit
        ],
    )


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        audit(sys.argv[2])
    else:
        sensitivity(*sys.argv[1:])
