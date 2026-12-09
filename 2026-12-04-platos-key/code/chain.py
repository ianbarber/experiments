"""Direct and two-hop rotations on the same three-way known facts and endpoint layers."""

import numpy as np
from probes import selected
from study import RESULTS, WORK, save
from transfer import Coordinates, Study, acc, pairs, rotation, score

if __name__ == "__main__":
    st = Study("mamba", "qwen", ["lfm"])
    st.tag = "mamba_to_qwen"
    a, b = selected(st)
    x = Coordinates(st.dk, st.train, a, 256)
    y = Coordinates(st.rk, st.train, b, 256)
    direct = rotation(x, y)
    middle = np.load(WORK / "keys_lfm.npy", mmap_mode="r")
    val = pairs(st.rows, st.ids, "val", 42, 128)

    def swaps(p, R):
        return score(
            st.lm, st.rows, p, y.restore(x.project([i for i, j in p]) @ R), st.rdepth[b]
        )

    candidates = []
    for slot in range(4):
        z = Coordinates(middle, st.train, slot, 256)
        chain = rotation(x, z) @ rotation(z, y)
        candidates.append((acc(swaps(val, chain)), slot, chain))
    _, slot, R = max(candidates, key=lambda v: v[0])
    result = {
        "train": len(st.train),
        "val_n": len(val),
        "endpoint_layers": [st.ddepth[a], st.rdepth[b]],
        "intermediate": [3, 6, 9, 12][slot],
        "val_by_intermediate": [v[0] for v in candidates],
    }
    for seed in (42, 43):
        p = pairs(st.rows, st.ids, "test", seed, 512)
        flat = swaps(p, direct)
        chained = swaps(p, R)
        result[str(seed)] = [
            {
                "donor": st.rows[i]["case"],
                "recipient": st.rows[j]["case"],
                "rel": st.rows[i]["rel"],
                "direct": v["hit"],
                "chain": w["hit"],
            }
            for (i, j), v, w in zip(p, flat, chained)
        ]
    save(RESULTS / "chain.json", result)
