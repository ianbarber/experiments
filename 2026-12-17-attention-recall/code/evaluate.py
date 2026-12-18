"""Frozen-model checks and paired attention transplants for two aligned prompt forms."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from corpus import CITIES, VOCAB, load, sha
from model import Decoder
from patch import forward, select
from train import LENGTH, ROOT, SEEDS, TRAIN, WEIGHTS

REWRITE = " {} can be found in"
OUTPUT = ROOT / "_output"
METRICS = ("state", "full", "logp")
MAX_ERROR = 0.001


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def groups(tok, panel, device):
    groups = defaultdict(list)
    for i, (name, _) in enumerate(panel):
        city = tok.encode(" " + name).ids
        source = tok.encode(TRAIN[0].format(name)).ids
        target = tok.encode(REWRITE.format(name)).ids
        if not (
            source[:-4] == target[:-4] == city and source[-1] == target[-1] and source != target
        ):
            raise ValueError(f"Unaligned item {i}")
        groups[len(city)].append((i, source, target))
    for size, rows in sorted(groups.items()):
        ids, source, target = zip(*rows)
        yield (
            size,
            np.array(ids),
            torch.tensor(source, device=device),
            torch.tensor(target, device=device),
        )


def measure(z, answers, states):
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite logits")
    choice = states[z[:, states].argmax(-1)]
    logp = z.log_softmax(-1).gather(1, answers[:, None])[:, 0]
    return (
        torch.stack([choice == answers, z.argmax(-1) == answers, logp], -1)
        .cpu()
        .numpy()
        .astype(float)
    )


def gate_check(z, ref, states):
    diff = (z - ref).abs().max().item()
    if not diff < MAX_ERROR:
        raise ValueError(f"Logit mismatch {diff}")
    for x, y in [(z, ref), (z[:, states], ref[:, states])]:
        if not torch.equal(x.argmax(-1), y.argmax(-1)):
            raise ValueError("Top choices disagree")
    return diff


def screen(n_controls, n_success, reference, base):
    eligible = n_controls > 0
    discordant = eligible & (reference[:, 0] == 1) & (base[:, 0] == 0)
    paired = discordant & (n_success > 0)
    if not eligible.any():
        raise RuntimeError("No matched donors")
    gap = (reference[eligible, 0] - base[eligible, 0]).mean()
    if eligible.sum() < 115 or paired.sum() < 50 or gap < 0.30:
        raise RuntimeError(
            f"Stop: {eligible.sum()} eligible, {paired.sum()} matched misses, gap {gap}"
        )
    return eligible, discordant, paired


def donor_average(values, recipient, n):
    sums = np.zeros((n, len(METRICS)))
    np.add.at(sums, recipient, values)
    count = np.bincount(recipient, minlength=n)
    mean = np.full_like(sums, np.nan)
    np.divide(sums, count[:, None], where=count[:, None] > 0, out=mean)
    return count, mean


@torch.inference_mode()
def run(seed, weights, data, tok, panel, device, intervene):
    path = weights / f"{seed}.pt"
    model = Decoder(VOCAB, LENGTH).to(device).eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    states = torch.tensor(data["states"], device=device, dtype=torch.long)
    y = torch.tensor(data["answer"], device=device, dtype=torch.long)
    scores = defaultdict(lambda: np.full((CITIES, len(METRICS)), np.nan))
    counts = np.zeros(CITIES, dtype=int)
    hits = counts.copy()
    lengths = counts.copy()
    errors = {"native": 0.0, "self": 0.0, "positive": 0.0}
    for length, ids, source, target in groups(tok, panel, device):
        lengths[ids] = length
        answers = y[ids]
        good = forward(model, source)
        weak = forward(model, target)
        for clean, prompt in [(good, source), (weak, target)]:
            native = model(prompt, positions=[-1])[:, 0]
            errors["native"] = max(errors["native"], gate_check(clean.logits, native, states))
        sham = forward(model, target, weak)
        output = forward(model, target, good, site="output")
        errors["self"] = max(errors["self"], gate_check(sham.logits, weak.logits, states))
        errors["positive"] = max(errors["positive"], gate_check(output.logits, good.logits, states))
        scores["trained"][ids] = measure(good.logits, answers, states)
        scores["rewrite"][ids] = measure(weak.logits, answers, states)
        labels = data["answer"][ids]
        recipient, donor = np.nonzero(labels[:, None] != labels[None, :])
        donor_hit = scores["trained"][ids[donor], 0] == 1
        counts[ids] = np.bincount(recipient, minlength=len(ids))
        hits[ids] = np.bincount(recipient[donor_hit], minlength=len(ids))
        if not intervene:
            continue
        conditions = [
            ("same", target, good, None, "last"),
            ("all_rows", target, good, None, "all"),
            ("reverse", source, weak, None, "last"),
        ]
        conditions.extend(
            (f"layer_{i + 1}", target, good, [i], "last") for i in range(len(model.blocks))
        )
        for key, prompt, trace, layers, site in conditions:
            z = forward(model, prompt, trace, layers, site).logits
            scores[key][ids] = measure(z, answers, states)
        if len(recipient):
            # Score every pair, then average within place, including misses.
            borrowed = forward(model, target[recipient], select(good, donor)).logits
            values = measure(borrowed, answers[recipient], states)
            counts[ids], scores["other"][ids] = donor_average(values, recipient, len(ids))
            hits[ids], scores["other_correct"][ids] = donor_average(
                values[donor_hit], recipient[donor_hit], len(ids)
            )
    eligible, miss, matched = screen(counts, hits, scores["trained"], scores["rewrite"])
    checks = dict(
        seed=seed,
        checkpoint_sha256=sha(path),
        places=int(eligible.sum()),
        trained_hits=int(scores["trained"][eligible, 0].sum()),
        rewrite_hits=int(scores["rewrite"][eligible, 0].sum()),
        misses=int(miss.sum()),
        matched_misses=int(matched.sum()),
        pairs=int(counts.sum()),
        **errors,
    )
    rows = []
    for i in np.flatnonzero(eligible):
        row = {
            "seed": seed,
            "place_id": int(i),
            "name_tokens": int(lengths[i]),
            "other_n": int(counts[i]),
            "other_correct_n": int(hits[i]),
            "miss": int(miss[i]),
            "matched_miss": int(matched[i]),
        }
        for k, values in scores.items():
            for metric, value in zip(METRICS, values[i]):
                if not np.isfinite(value) and (k != "other_correct" or hits[i]):
                    raise ValueError(f"Missing result for {seed}, {i}, {k}")
                row[f"{k}_{metric}"] = float(value) if np.isfinite(value) else ""
        rows.append(row)
    return checks, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    data, tok, panel = load()
    a.out.mkdir(exist_ok=True, parents=True)
    checks, rows = [], []
    for seed in SEEDS:
        check, batch = run(seed, a.weights, data, tok, panel, a.device, not a.check_only)
        checks.append(check)
        rows.extend(batch)
        print(check, flush=True)
    write(a.out / "checks.csv", checks)
    if not a.check_only:
        write(a.out / "places.csv", rows)


if __name__ == "__main__":
    main()
