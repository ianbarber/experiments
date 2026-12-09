"""Describe how teacher-answer training affects output length and reference inclusion."""

import json

import numpy as np
import torch
from data import RESULTS, WORK, save, words


def main():
    rows = [
        r for r in json.loads((WORK / "rows.json").read_text()) if r["split"] == "test"
    ]
    output = {}
    for path in sorted(WORK.glob("raw_*.pt")):
        texts = torch.load(path, weights_only=True)
        stats = []
        for r in rows:
            text = texts[r["id"], "original"]
            line = next((s for s in text.splitlines() if s.strip()), "")
            answer = words(line)
            refs = [words(s) for s in r["refs"]]
            contains = any(
                ref
                and any(
                    answer[i : i + len(ref)] == ref
                    for i in range(len(answer) - len(ref) + 1)
                )
                for ref in refs
            )
            stats.append([len(answer), contains])
        values = np.asarray(stats)
        output[path.stem.removeprefix("raw_")] = {
            "mean_normalized_words": float(values[:, 0].mean()),
            "median_normalized_words": float(np.median(values[:, 0])),
            "contains_reference": float(values[:, 1].mean()),
        }
    assert len(output) == 7
    save(RESULTS / "answer_style.json", output)


if __name__ == "__main__":
    main()
