"""Fit on subject-disjoint landmarks, select layers on validation, and swap test subjects."""

import argparse
import json
import random
from collections import Counter, defaultdict

import numpy as np
from scipy import linalg
from study import LM, RESULTS, WORK, normalized, readrows, save


def overlap(names):
    known = []
    for name in names:
        records = json.loads((WORK / f"native_{name}.json").read_text())
        known.append({int(i) for i, v in records.items() if v["hit"]})
    return sorted(set.intersection(*known))


def pairs(rows, ids, split, seed, limit):
    rng = random.Random(seed)
    candidates = [i for i in ids if rows[i]["split"] == split]
    rng.shuffle(candidates)
    subjects = set()
    unique = []
    for i in candidates:
        name = normalized(rows[i]["subject"])
        if name not in subjects:
            subjects.add(name)
            unique.append(i)
    result = []

    def take(pool):
        by_answer = defaultdict(list)
        for i in pool:
            by_answer[normalized(rows[i]["answer"])].append(i)
        while len(by_answer) > 1:
            labels = list(by_answer)
            rng.shuffle(labels)
            labels.sort(key=lambda a: len(by_answer[a]), reverse=True)
            a, b = labels[:2]
            pair = [by_answer[a].pop(), by_answer[b].pop()]
            rng.shuffle(pair)
            result.append(pair)
            for k in (a, b):
                if not by_answer[k]:
                    del by_answer[k]
        return [i for rem in by_answer.values() for i in rem]

    bytemplate = defaultdict(list)
    for i in unique:
        bytemplate[(rows[i]["rel"], rows[i]["template"])].append(i)
    left = defaultdict(list)
    for (rel, _), group in bytemplate.items():
        left[rel].extend(take(group))
    for group in left.values():
        take(group)
    rng.shuffle(result)
    return result[:limit]


class Coordinates:
    def __init__(self, keys, train, slot, k):
        self.keys = keys
        self.slot = slot
        x = keys[train, slot].astype(np.float64)
        self.mean = x.mean(0)
        x -= self.mean
        if x.shape[0] < x.shape[1]:
            eigen, u = linalg.eigh(x @ x.T, driver="evd")
            basis = None
        else:
            eigen, basis = linalg.eigh(x.T @ x, driver="evd")
        eig = np.maximum(eigen[::-1], 0)
        # Covariance eigenvalues are reliable only above its numerical noise floor.
        tol = eig[0] * max(x.shape) * np.finfo(float).eps
        self.rank = int(sum(eig > tol))
        self.spectrum = [
            float(v)
            for v in np.sqrt(eig)[
                [0, min(15, len(eig) - 1), min(255, len(eig) - 1), -1]
            ]
        ]
        self.variance = 1.0
        self.basis = None
        if k is not None:
            k = min(k, self.rank)
            assert k > 0
            if basis is None:
                basis = (x.T @ u[:, -k:]) / np.sqrt(eigen[-k:])
            self.basis = basis[:, -k:][:, ::-1].astype(np.float32)
            self.variance = float(eig[:k].sum() / eig.sum())
        self.mean = self.mean.astype(np.float32)
        self.train = x.astype(np.float32)
        if self.basis is not None:
            self.train = self.train @ self.basis

    def project(self, ids):
        v = self.keys[ids, self.slot].astype(np.float32) - self.mean
        return v if self.basis is None else v @ self.basis

    def restore(self, y):
        return self.mean + (y if self.basis is None else y @ self.basis.T)


def correspondence(rows, train, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(train))
    byrel = defaultdict(list)
    for i, t in enumerate(train):
        byrel[rows[t]["rel"]].append(i)
    for group in byrel.values():
        group = rng.permutation(group)
        idx[group] = np.roll(group, 1)
    return idx


def rotation(x, y, perm=None):
    target = y.train if perm is None else y.train[perm]
    cross = x.train.T @ target
    u, _, v = linalg.svd(
        cross, full_matrices=False, check_finite=False, lapack_driver="gesdd"
    )
    return (u @ v) * (np.linalg.norm(y.train) / np.linalg.norm(x.train))


def random_rotation(x, y, seed):
    d, e = x.train.shape[1], y.train.shape[1]
    g = (
        np.random.default_rng(seed)
        .normal(size=(max(d, e), min(d, e)))
        .astype(np.float32)
    )
    q, r = linalg.qr(g, mode="economic")
    q *= np.sign(np.diag(r))
    return (q if d >= e else q.T) * (np.linalg.norm(y.train) / np.linalg.norm(x.train))


def score(lm, rows, p, vectors=None, depth=None):
    out = lm.generate(
        [j for i, j in p],
        [rows[i]["answer"] for i, j in p],
        depth=depth,
        vectors=vectors,
    )
    return out


def acc(out):
    return float(np.mean([v["hit"] for v in out]))


def training_ids(rows, eligible):
    result = []
    seen = set()
    for i in eligible:
        row = rows[i]
        subject = normalized(row["subject"])
        if row["split"] == "train" and subject not in seen:
            result.append(i)
            seen.add(subject)
    return result


class Study:
    def __init__(self, d, r, comparable=()):
        self.d, self.r = d, r
        self.rows = readrows()
        self.ids = overlap([d, r, *comparable])
        self.train = training_ids(self.rows, self.ids)
        self.dk = np.load(WORK / f"keys_{d}.npy", mmap_mode="r")
        self.rk = np.load(WORK / f"keys_{r}.npy", mmap_mode="r")
        self.k = (
            None
            if len(self.train) > max(self.dk.shape[2], self.rk.shape[2])
            else min(256, len(self.train) - 1)
        )
        self.ddepth = depths(d)
        self.rdepth = depths(r)
        self.lm = LM(r, self.rows)
        self.tag = f"{d}_to_{r}" + (
            "_common_" + "_".join(comparable) if comparable else ""
        )
        print(
            self.tag,
            "common",
            len(self.ids),
            "train",
            len(self.train),
            "PC",
            self.k,
            flush=True,
        )

    def coordinates(self, k, slots=None):
        ds, rs = slots if slots else (range(4), range(4))
        return (
            {i: Coordinates(self.dk, self.train, i, k) for i in ds},
            {i: Coordinates(self.rk, self.train, i, k) for i in rs},
        )

    def run(self):
        rows = self.rows
        val = pairs(rows, self.ids, "val", 42, 128)
        x, y = self.coordinates(self.k)
        if self.k is None and any(
            c.rank < c.train.shape[1] for c in [*x.values(), *y.values()]
        ):
            self.k = 256
            x, y = self.coordinates(self.k)
        perm = correspondence(rows, self.train, 42)
        vid = [i for i, j in val]
        grid = []
        maps = {}
        selfval = {}
        for b in range(4):
            selfval[b] = acc(score(self.lm, rows, val, self.rk[vid, b], self.rdepth[b]))
            for a in range(4):
                record = {"a": a, "b": b, "self_swap": selfval[b]}
                for name, permute in (("fit", None), ("shuffle", perm)):
                    R = rotation(x[a], y[b], permute)
                    maps[a, b, name] = R
                    v = y[b].restore(x[a].project(vid) @ R)
                    record[name] = acc(score(self.lm, rows, val, v, self.rdepth[b]))
                grid.append(record)
            print(self.tag, "validated recipient", self.rdepth[b], flush=True)
            save(WORK / f"val_{self.tag}.json", grid)
        fit = max(grid, key=lambda v: v["fit"])
        null = max(grid, key=lambda v: v["shuffle"])
        a, b = fit["a"], fit["b"]
        na, nb = null["a"], null["b"]
        stats = {
            "donor": self.d,
            "recipient": self.r,
            "common": len(self.ids),
            "train": len(self.train),
            "train_relations": dict(Counter(rows[i]["rel"] for i in self.train)),
            "val_n": len(val),
            "pc": self.k,
            "donor_layers": self.ddepth,
            "recipient_layers": self.rdepth,
            "selected": [self.ddepth[a], self.rdepth[b]],
            "null_selected": [self.ddepth[na], self.rdepth[nb]],
            "grid": grid,
            "donor_spectra": [c.spectrum for c in x.values()],
            "recipient_spectra": [c.spectrum for c in y.values()],
            "donor_rank": [c.rank for c in x.values()],
            "recipient_rank": [c.rank for c in y.values()],
        }
        for seed in (42, 43):
            p = pairs(rows, self.ids, "test", seed, 512)
            did = [i for i, j in p]
            rid = [j for i, j in p]
            perm = correspondence(rows, self.train, seed)
            S = maps[a, b, "shuffle"] if seed == 42 else rotation(x[a], y[b], perm)
            NS = maps[na, nb, "shuffle"] if seed == 42 else rotation(x[na], y[nb], perm)
            cond = {
                "native": (None, None),
                "self_swap": (self.rk[did, b], b),
                "fit": (y[b].restore(x[a].project(did) @ maps[a, b, "fit"]), b),
                "shuffle": (y[b].restore(x[a].project(did) @ S), b),
                "random": (
                    y[b].restore(x[a].project(did) @ random_rotation(x[a], y[b], seed)),
                    b,
                ),
                "tuned_shuffle": (y[nb].restore(x[na].project(did) @ NS), nb),
            }
            if (
                seed == 42
                and self.d in ("lfm", "qwen", "mamba")
                and self.r in ("lfm", "qwen", "mamba")
            ):
                for k in (16, 64, 256):
                    if self.k == k:
                        continue
                    xx, yy = self.coordinates(k, ([a], [b]))
                    cond[f"pc{k}"] = (
                        yy[b].restore(xx[a].project(did) @ rotation(xx[a], yy[b])),
                        b,
                    )
            outcome = {
                key: score(
                    self.lm, rows, p, v, None if slot is None else self.rdepth[slot]
                )
                for key, (v, slot) in cond.items()
            }
            if seed == 42:
                # Quantizing the stored states is part of extraction. Check the replay.
                replay = self.lm.generate(
                    rid[:32],
                    [rows[i]["answer"] for i in rid[:32]],
                    depth=self.rdepth[b],
                    vectors=self.rk[rid[:32], b],
                )
                base = self.lm.generate(rid[:32], [rows[i]["answer"] for i in rid[:32]])
                stats["replay"] = {
                    "n": len(replay),
                    "equal": sum(o == s for o, s in zip(replay, base)),
                }
            details = [
                dict(
                    donor=rows[i]["case"],
                    recipient=rows[j]["case"],
                    rel=rows[i]["rel"],
                    **{key: int(v[n]["hit"]) for key, v in outcome.items()},
                )
                for n, (i, j) in enumerate(p)
            ]
            save(RESULTS / f"{self.tag}_{seed}.json", details)
            stats[str(seed)] = {key: acc(v) for key, v in outcome.items()}
            if seed == 42:
                save(WORK / f"outputs_{self.tag}.json", outcome)
            print(self.tag, seed, len(p), stats[str(seed)], flush=True)
        save(RESULTS / f"{self.tag}_design.json", stats)


def depths(name):
    n = {"lfm": 24, "qwen": 24, "mamba": 48, "large": 64, "llada": 32}[name]
    return [int(n * i / 8 + 0.5) for i in range(1, 5)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("donor")
    parser.add_argument("recipient")
    parser.add_argument("--common", nargs="*", default=[])
    args = parser.parse_args()
    Study(args.donor, args.recipient, args.common).run()
