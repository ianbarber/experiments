"""Apply the frozen maps and prespecified controls after recipient strata are locked."""

import csv
import hashlib
import random
from collections import Counter, defaultdict

import numpy as np
from rescue_checks import write_csv
from rescue_screen import CACHE, OUT, corpus, frozen, load
from study import LM, RESULTS, WORK, normalized, save
from transfer import Coordinates, correspondence, depths, random_rotation, rotation


def coordinate_pair(rows, donor):
    train, validation_pairs, seen, val, a, b = frozen(rows, donor)
    coords = []
    hashes = {}
    design = load(RESULTS / f"{donor}_to_lfm_design.json")
    for name, layer, spectrum in [
        (donor, a, "donor_spectra"),
        ("lfm", b, "recipient_spectra"),
    ]:
        slot = depths(name).index(layer)
        keys = np.load(WORK / f"keys_{name}.npy", mmap_mode="r")
        c = Coordinates(keys, train, slot, 256)
        np.testing.assert_allclose(
            c.spectrum[:3], design[spectrum][slot][:3], rtol=1e-5
        )
        coords.append(c)
        hashes[name] = hashlib.sha256(keys[train, slot].tobytes()).hexdigest()
    save(
        OUT / f"frozen_{donor}.json",
        {
            "donor_block": a,
            "recipient_block": b,
            "pc": 256,
            "landmark_cases": [rows[i]["case"] for i in train],
            "validation_case_pairs": [
                [rows[i]["case"], rows[j]["case"]] for i, j in validation_pairs
            ],
            "landmark_state_sha256": hashes,
            "scale": float(
                np.linalg.norm(coords[1].train) / np.linalg.norm(coords[0].train)
            ),
        },
    )
    return train, seen | val, coords[0], coords[1], b


def project(keys, ids, x):
    return (keys[ids, 0].astype(np.float32) - x.mean) @ x.basis


def global_permutation(n):
    order = np.random.default_rng(42).permutation(n)
    perm = np.empty_like(order)
    perm[order] = np.roll(order, 1)
    return perm


def main():
    rows, n, _ = corpus()
    ids = load(CACHE / "eligible.json")
    checks = list(csv.DictReader((OUT / "checks.csv").open()))
    assert [int(r["case"]) for r in checks] == [rows[i]["case"] for i in ids]
    tr, extra_exclusion, x, y, depth = coordinate_pair(rows, "large")
    lm = LM("lfm", rows)
    golds = [rows[i]["answer"] for i in ids]
    keys = np.load(CACHE / "large.npy", mmap_mode="r")
    large = load(CACHE / "large.json")
    bank = defaultdict(list)
    for i in range(n):
        if large[str(i)]["hit"] and large[str(i)]["valid"]:
            bank[rows[i]["rel"]].append(i)
    counts = defaultdict(Counter)
    tr_rel = defaultdict(list)
    for i in tr:
        rr = rows[i]
        tr_rel[rr["rel"]].append(i)
        counts[rr["rel"]][normalized(rr["answer"])] += 1
    seen_labels = {normalized(rows[i]["answer"]) for i in tr}
    meta = []
    src = {"same_answer": [], "different_answer": []}
    for i in ids:
        r = rows[i]
        gold = normalized(r["answer"])
        group = normalized(r["subject"])
        rel = r["rel"]
        assert group not in extra_exclusion
        modes = counts[rel]
        record = {
            "case": r["case"],
            "group": group,
            "rel": rel,
            "split": r["split"],
            "answer_seen": int(gold in seen_labels),
            "modal": (
                "no_landmarks"
                if not modes
                else str(int(modes[gold] == max(modes.values())))
            ),
        }
        rng = random.Random(42 + r["case"])
        for name, want_same in [("same_answer", True), ("different_answer", False)]:
            candidates = [
                j
                for j in bank[rel]
                if normalized(rows[j]["subject"]) != group
                and (normalized(rows[j]["answer"]) == gold) == want_same
            ]
            j = rng.choice(candidates) if candidates else None
            src[name].append(j)
            record[name + "_case"] = rows[j]["case"] if j is not None else ""
        meta.append(record)
    # Publish a numeric subject group identifier, the smallest canonical case ID
    # for that normalized subject. This also links subjects across relations.
    group_ids = {}
    for r in rows[:n]:
        name = normalized(r["subject"])
        group_ids[name] = min(r["case"], group_ids.get(name, r["case"]))
    for row in meta:
        row["group"] = group_ids[row["group"]]

    def apply(name, offsets, vectors):
        for r in meta:
            r[name] = ""
        values = lm.generate(
            [ids[j] for j in offsets],
            [golds[j] for j in offsets],
            depth=depth,
            vectors=vectors,
        )
        for j, out in zip(offsets, values):
            meta[j][name] = int(out["hit"])
        print(name, len(offsets), sum(v["hit"] for v in values), flush=True)
        write_csv(CACHE / "partial_conditions.csv", meta)

    all_offsets = list(range(len(ids)))
    z = project(keys, ids, x)
    fitted = rotation(x, y)
    for label, mat in [
        ("fitted", fitted),
        ("random", random_rotation(x, y, 42)),
        ("global_shuffle", rotation(x, y, global_permutation(len(tr)))),
        ("relation_shuffle", rotation(x, y, correspondence(rows, tr, 42))),
    ]:
        apply(label, all_offsets, y.restore(z @ mat))
    apply(
        "training_mean", all_offsets, np.broadcast_to(y.mean, (len(ids), len(y.mean)))
    )
    means = {
        rel: y.keys[indices, y.slot].astype(np.float32).mean(axis=0)
        for rel, indices in tr_rel.items()
    }
    valid = [j for j, i in enumerate(ids) if rows[i]["rel"] in means]
    apply("relation_mean", valid, np.stack([means[rows[ids[j]]["rel"]] for j in valid]))
    for label, other in src.items():
        valid = [j for j, k in enumerate(other) if k is not None]
        apply(
            label,
            valid,
            y.restore(project(keys, [other[j] for j in valid], x) @ fitted),
        )
    ceiling = np.load(CACHE / "ceiling.npy", mmap_mode="r")
    slots = np.load(CACHE / "ceiling_slots.npy")
    dark = [j for j, check in enumerate(checks) if int(check["dark"])]
    apply("three_shot_state", dark, ceiling[slots[dark], 0])
    _, small_exclusion, sx, sy, s_depth = coordinate_pair(rows, "qwen")
    assert s_depth == depth
    small = load(CACHE / "qwen.json")
    valid = [
        j
        for j, i in enumerate(ids)
        if small[str(i)]["hit"]
        and small[str(i)]["valid"]
        and normalized(rows[i]["subject"]) not in small_exclusion
    ]
    s_keys = np.load(CACHE / "qwen.npy", mmap_mode="r")
    small_pred = sy.restore(
        project(s_keys, [ids[j] for j in valid], sx) @ rotation(sx, sy)
    )
    apply("small_fitted", valid, small_pred)
    initial_test = [i for i in ids if small[str(i)]["hit"]]
    save(
        OUT / "secondary_screen.json",
        {
            "large_eligible": len(ids),
            "both_donor_hit": len(initial_test),
            "small_span_valid": sum(small[str(i)]["valid"] for i in initial_test),
            "clear_of_both_designs": len(valid),
            "original_test": sum(meta[j]["split"] == "test" for j in valid),
        },
    )
    write_csv(OUT / "conditions.csv", meta)


if __name__ == "__main__":
    main()
