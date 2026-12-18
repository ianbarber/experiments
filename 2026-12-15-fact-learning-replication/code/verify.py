"""Score every held-out phrasing of every fact using only a single sentence."""

import argparse
import csv
import json
from pathlib import Path

import torch

from catalog import FIELDS, N_TRAIN, Catalog
from model import Decoder


@torch.inference_mode()
def verify(folder, device):
    cfg = json.loads((folder / "config.json").read_text())
    weights = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    model = Decoder(**weights["config"])
    model.load_state_dict(weights["model"])
    model.to(device).eval()
    c = Catalog(cfg["items"], cfg["probes"], cfg["seed"], device)
    if weights["words"] != c.words:
        raise ValueError(f"Unexpected vocabulary in {folder}")

    # Construct prefixes directly from the held-out index table. Remove both
    # the value and punctuation before running the model, even for the last field.
    rows = []
    subset = c.size // cfg["factor"]
    for name, start, stop in (
        ("subset", 0, subset),
        ("rest", subset, c.size),
        ("novel", c.size, c.size + c.novel),
    ):
        totals = torch.zeros(5, dtype=torch.float64, device=device)
        for begin in range(start, stop, 128):
            batch = slice(begin, min(stop, begin + 128))
            picks = c.split[batch, :, N_TRAIN:]
            patterns = c.patterns[c.fields[:, None], picks, :-2]
            names = c.names[batch, None, None, :].expand(-1, len(FIELDS), picks.size(-1), -1)
            inputs = torch.where(
                patterns < 0, names.gather(3, (-patterns - 1).clamp_min(0)), patterns
            )
            inputs = torch.nn.functional.pad(inputs.flatten(0, 2), (1, 0))
            targets = c.values[batch, :, None].expand_as(picks).flatten()
            with torch.autocast(
                device, dtype=torch.bfloat16, enabled=cfg["bf16"] and device == "cuda"
            ):
                logits = model(inputs, [-1])[:, 0].float()
            logp = logits.log_softmax(-1)
            conf, pred = logp.exp().max(-1)
            correct = pred == targets
            totals[0] += targets.numel()
            totals[1] += correct.sum()
            totals[2] -= logp.gather(1, targets[:, None]).sum()
            totals[3] += conf.sum()
            totals[4] += ((~correct) & (conf > 0.5)).sum()
        count, hits, loss, conf, wrong = totals.tolist()
        rows.append(
            {
                "schedule": cfg["schedule"],
                "seed": cfg["seed"],
                "group": name,
                "prompts": int(count),
                "correct": int(hits),
                "accuracy": hits / count,
                "loss": loss / count,
                "confidence": conf / count,
                "wrong50": wrong / count,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results/isolated.csv"))
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    rows = []
    for checkpoint in sorted(args.runs.glob("*/final.pt")):
        result = verify(checkpoint.parent, args.device)
        rows.extend(result)
        print(
            checkpoint.parent,
            "  ".join(f"{r['group']} {r['accuracy']:.3%}" for r in result),
            flush=True,
        )
    if not rows:
        parser.error("No saved models")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
