"""Measure held-out geometry after removing specified pairwise surface statistics."""

import json
import re
from collections import Counter

import numpy as np
import torch
from data import RESULTS, WORK, save


def overlap(texts):
    counts = [Counter(re.findall(r"\w+", s.casefold())) for s in texts]
    tokens = sorted(set().union(*(set(c) for c in counts)))
    index = {w: k for k, w in enumerate(tokens)}
    x = np.zeros((len(texts), len(tokens)), dtype=np.float32)
    for i, c in enumerate(counts):
        for word, n in c.items():
            x[i, index[word]] = n
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x @ x.T


def main():
    rows = [
        r for r in json.loads((WORK / "rows.json").read_text()) if r["split"] == "test"
    ]
    n = len(rows)
    i, j = np.triu_indices(n, 1)
    features = [np.ones(len(i))]
    for field in ("context", "question"):
        texts = [r[field] for r in rows]
        lengths = np.log([len(t.split()) for t in texts])
        features.extend(
            [
                (lengths[i] + lengths[j]) / 2,
                np.abs(lengths[i] - lengths[j]),
                overlap(texts)[i, j],
            ]
        )
    for values in [
        [r["title"] for r in rows],
        [r["question"].casefold().split()[0] for r in rows],
    ]:
        values = np.asarray(values)
        features.append(values[i] == values[j])
    design = np.stack(features, 1)

    def residual(states):
        x = states.double().numpy()
        x -= x.mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        cos = (x @ x.T)[i, j]
        coefficients = np.linalg.lstsq(design, cos, rcond=None)[0]
        return cos - design @ coefficients

    teacher = residual(
        torch.stack(
            [
                torch.load(WORK / "teacher" / (r["id"] + ".pt"), weights_only=True)[
                    "state"
                ]
                for r in rows
            ]
        )
    )
    output = {}
    for path in sorted(WORK.glob("heldout_*.pt")):
        output[path.stem.removeprefix("heldout_")] = np.corrcoef(
            teacher, residual(torch.load(path, weights_only=True))
        )[0, 1]
    assert len(output) == 7
    save(RESULTS / "adjusted_geometry.json", output)


if __name__ == "__main__":
    main()
