"""A correspondence control without a single identical subject in the training pairs."""

from collections import Counter, defaultdict

import numpy as np
from probes import selected
from study import RESULTS, normalized, save
from transfer import Coordinates, Study, correspondence, pairs, rotation, score


def run(d, r):
    study = Study(d, r)
    a, b = selected(study)

    def label(i):
        row = study.rows[i]
        return (row["rel"], normalized(row["answer"]))

    frequencies = Counter(label(i) for i in study.train)
    train = [i for i in study.train if frequencies[label(i)] > 1]
    xx = Coordinates(study.dk, train, a, 256)
    yy = Coordinates(study.rk, train, b, 256)
    exact = rotation(xx, yy)
    groups = defaultdict(list)
    for idx, i in enumerate(train):
        groups[label(i)].append(idx)
    obj = {"train": len(train), "cells": len(groups)}
    for seed in (42, 43):
        rng = np.random.default_rng(seed)
        order = np.arange(len(train))
        for indices in groups.values():
            g = rng.permutation(indices)
            order[g] = np.roll(g, 1)
        assert (order != np.arange(len(train))).all()
        shuffled = rotation(xx, yy, order)
        blind = rotation(xx, yy, correspondence(study.rows, train, seed))
        p = pairs(study.rows, study.ids, "test", seed, 512)
        z = xx.project([i for i, j in p])
        conditions = {
            k: score(study.lm, study.rows, p, yy.restore(z @ q), study.rdepth[b])
            for k, q in (
                ("exact", exact),
                ("same_answer", shuffled),
                ("same_relation", blind),
            )
        }
        obj[str(seed)] = [
            dict(
                donor=study.rows[i]["case"],
                recipient=study.rows[j]["case"],
                rel=study.rows[i]["rel"],
                **{k: v[n]["hit"] for k, v in conditions.items()},
            )
            for n, (i, j) in enumerate(p)
        ]
    save(RESULTS / f"groups_{study.tag}.json", obj)


if __name__ == "__main__":
    for edge in (
        ("lfm", "qwen"),
        ("qwen", "lfm"),
        ("mamba", "qwen"),
        ("qwen", "mamba"),
        ("llada", "qwen"),
        ("large", "lfm"),
    ):
        run(*edge)
