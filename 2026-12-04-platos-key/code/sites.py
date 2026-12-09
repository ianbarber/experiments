"""Move the self-swap to the explicit answer inside both subjects, on identical trials."""

import json
import re

import numpy as np
from study import LM, RESULTS, readrows, save, tokenize


def inside(row):
    pattern = r"(?<!\w)" + re.escape(row["answer"]) + r"(?!\w)"
    mention = re.search(pattern, row["subject"], re.IGNORECASE)
    if mention is None:
        return None
    return {
        **row,
        "start": row["start"] + mention.start(),
        "end": row["start"] + mention.end(),
    }


def run(tag):
    design = json.loads((RESULTS / f"{tag}_design.json").read_text())
    layer = design["selected"][1]
    rows = readrows()
    bycase = {r["case"]: r for r in rows}
    ans = {}
    evidence = {}
    for seed in (42, 43):
        rows42 = json.loads((RESULTS / f"{tag}_{seed}.json").read_text())
        keep = []
        for row in rows42:
            d, r = [bycase[row[k]] for k in ("donor", "recipient")]
            if inside(d) is not None and inside(r) is not None:
                for key in (d, r):
                    ans[key["case"]] = inside(key)
                keep.append(row)
        evidence[seed] = keep
    keys = list(ans)
    ind = {v: i for i, v in enumerate(keys)}
    spans = [ans[k] for k in keys]
    lm = LM(design["recipient"], spans)
    _, old = tokenize(lm.tok, [bycase[k] for k in keys])
    bank = np.empty((len(spans), 4, lm.width), np.float16)
    ok = [i for i, p in enumerate(lm.pos) if p >= 0 and p != old[i]]
    lm.generate(ok, [spans[i]["answer"] for i in ok], capture=bank)
    output = {}
    for seed, group in evidence.items():
        g = [
            row
            for row in group
            if all(ind[row[k]] in ok for k in ("donor", "recipient"))
        ]
        d = [ind[z["donor"]] for z in g]
        r = [ind[z["recipient"]] for z in g]
        patch = lm.generate(
            r,
            [spans[i]["answer"] for i in d],
            depth=layer,
            vectors=bank[d, lm.depths.index(layer)],
        )
        output[str(seed)] = [
            {
                "donor": v["donor"],
                "recipient": v["recipient"],
                "rel": v["rel"],
                "subject_end": v["self_swap"],
                "answer_site": o["hit"],
            }
            for v, o in zip(g, patch)
        ]
    save(RESULTS / f"sites_{tag}.json", output)


if __name__ == "__main__":
    for tag in ("lfm_to_qwen", "qwen_to_lfm", "qwen_to_mamba"):
        run(tag)
