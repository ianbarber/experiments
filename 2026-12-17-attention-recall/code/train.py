"""Recreate the five varied-wording models from scratch. No evaluation data enters training."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from corpus import CITIES, VOCAB, N, load
from model import Decoder

SEEDS = (11, 22, 33, 44, 55)
ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "_weights"
BATCH, LENGTH, WIDTH = 60, 128, 129
START, END, FINAL, EXTRA = 1024, 2048, 2560, 1024
TRAIN = (
    " {} is located in",
    " You can find {} in",
    " {} is a part of",
    " The state for {} is",
)


def assignment(rng, answers):
    """Deal adjacent places of the same state to different templates."""
    indices = np.concatenate(
        [rng.permutation(np.flatnonzero(answers == a)) for a in rng.permutation(np.unique(answers))]
    )
    forms = np.empty(CITIES, dtype=int)
    forms[indices] = np.tile(rng.permutation(4), CITIES // 4)
    return forms


def insert_contexts(rng, data, count):
    # A fresh crop for every fact. Require a sentence break and exclude other state labels.
    train = data["train"]
    rows = []
    positions = []
    while len(rows) < count:
        ids = rng.integers(len(train), size=count)
        starts = rng.integers(256 - LENGTH, size=count)
        windows = train[ids[:, None], starts[:, None] + np.arange(WIDTH)]
        valid = (windows[:, :-1] == data["period"]) & data["space"][windows[:, 1:]]
        valid[:, :24] = False
        valid[:, 99:] = False
        keep = valid.any(1) & ~np.isin(windows, data["states"]).any(1)
        cuts = (rng.random(valid.shape) * valid).argmax(1) + 1
        rows.extend(windows[keep])
        positions.extend(cuts[keep])
    return np.stack(rows[:count]), np.array(positions[:count])


def draw_ids(seed, data, extra):
    # Start each place on the same form as in the original fixed-wording control.
    rng = np.random.default_rng([seed, 4])
    initial = assignment(rng, data["answer"])
    if extra:
        rng = np.random.default_rng([seed, 4, 1])
        ids = rng.integers(N, size=(EXTRA, BATCH))
        offsets = rng.integers(256 - LENGTH, size=(EXTRA, BATCH))
        places = np.concatenate([rng.permutation(CITIES) for _ in range(384)])
    else:
        stream = np.random.default_rng(seed)
        ids = stream.integers(N, size=(FINAL, BATCH))
        offsets = stream.integers(256 - LENGTH, size=(FINAL, BATCH))
        # Preserve the random draws for the four blocked groups and source
        # orders of the earlier passage experiment, which shared this stream.
        groups = (2 * stream.permutation(CITIES // 2)[:, None] + np.arange(2)).reshape(4, -1)
        stream.random((CITIES, 3))
        for group in groups:
            for _ in range(48):
                stream.permutation(group)
        places = np.concatenate([stream.permutation(CITIES) for _ in range(60)])
    form = (initial[places] + np.arange(len(places)) // CITIES) % 4
    context, cuts = insert_contexts(rng, data, len(places))
    return ids, offsets, places, form, context, cuts


def batches(seed, data, prompts, extra, device):
    ids, offsets, places, form, context, cuts = draw_ids(seed, data, extra)
    x = data["train"][ids[:, :, None], offsets[:, :, None] + np.arange(WIDTH)]
    facts = np.empty_like(context)
    for j, (city, k, cut) in enumerate(zip(places, form, cuts)):
        sentence = [*prompts[k][city], data["answer"][city], data["period"]]
        end = cut + len(sentence)
        facts[j, :cut] = context[j, :cut]
        facts[j, cut:end] = sentence
        facts[j, end:] = context[j, cut : cut + WIDTH - end]
    if extra:
        x[:, :48] = facts.reshape(EXTRA, 48, WIDTH)
    else:
        mid = (END - START) * 6
        x[START:END, :6] = facts[:mid].reshape(-1, 6, WIDTH)
        x[END:, :3] = facts[mid:].reshape(-1, 3, WIDTH)
    return torch.as_tensor(x, dtype=torch.long, device=device)


def train_phase(model, windows, device, extra):
    peak, floor = (0.0005, 0.00001) if extra else (0.001, 1e-7)
    opt = torch.optim.AdamW(
        model.parameters(), lr=peak, betas=(0.9, 0.95), weight_decay=0.1, fused=device == "cuda"
    )
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    for i, batch in enumerate(windows):
        opt.param_groups[0]["lr"] = (
            floor + (peak - floor) * (1 + math.cos(math.pi * i / (len(windows) - 1))) / 2
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % 512 == 0:
            print(
                "Step", i + 1 + int(extra) * FINAL, "batch loss", float(loss.detach()), flush=True
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    a = parser.parse_args()
    data, tok, panel = load()
    data["period"] = tok.token_to_id(".")
    data["space"] = np.array([tok.decode([i]).startswith(" ") for i in range(VOCAB)])
    prompts = [[tok.encode(form.format(c)).ids for c, _ in panel] for form in TRAIN]
    a.out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        target = a.out / f"{seed}.pt"
        if target.exists():
            raise FileExistsError(f"Choose a fresh output path for {target}")
        print("Seed", seed, flush=True)
        torch.manual_seed(seed)
        model = Decoder(VOCAB, LENGTH).to(a.device)
        for extra in (False, True):
            windows = batches(seed, data, prompts, extra, a.device)
            train_phase(model, windows, a.device, extra)
        torch.save(model.state_dict(), target)


if __name__ == "__main__":
    main()
