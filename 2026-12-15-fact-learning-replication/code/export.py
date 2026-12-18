"""Package aggregate learning curves and an offline replay from paired runs."""

import argparse
import csv
import json
from pathlib import Path


def export(folder, out):
    runs, curves = {}, []
    shared = steps = None
    for path in sorted(folder.glob("*/config.json")):
        cfg = json.loads(path.read_text())
        common = {
            k: cfg[k]
            for k in (
                "model",
                "parameters",
                "items",
                "probes",
                "baseline",
                "chance",
                "batch",
                "steps",
                "lr",
                "factor",
                "warm_steps",
                "eval_every",
            )
        }
        seed, schedule = cfg["seed"], cfg["schedule"]
        if cfg["switch"] != (cfg["warm_steps"] if schedule == "warmup" else 0):
            raise ValueError(f"Unexpected switch for {schedule}-{seed}")
        if schedule in runs.setdefault(seed, {}):
            raise ValueError(f"Duplicate {schedule} for seed {seed}")
        with path.with_name("metrics.csv").open() as file:
            rows = list(csv.DictReader(file))
        examples = [
            json.loads(s) for s in path.with_name("examples.jsonl").read_text().splitlines()
        ]
        step = [int(row["step"]) for row in rows]
        if not step or step[-1] != cfg["steps"] or [e["step"] for e in examples] != step:
            raise ValueError(f"Incomplete run in {path.parent}")
        if shared is not None and (common != shared or steps != step):
            raise ValueError("Use separate folders for different configurations")
        shared, steps = common, step
        curves.extend(dict(schedule=schedule, seed=seed, **row) for row in rows)
        # Keep only displayed values and two fixed synthetic probes in the replay.
        metrics = {
            k: [round(float(row[k]), 7) for row in rows]
            for k in (
                "known_loss",
                "known_acc",
                "subset_acc",
                "rest_acc",
                "novel_confidence",
                "novel_acc",
            )
        }
        for example in examples:
            for group in ("known", "novel"):
                probe = example[group]
                probe["prob"] = round(probe["prob"], 7)
                probe["top"] = [(word, round(p, 7)) for word, p in probe["top"]]
        runs[seed][schedule] = {"metrics": metrics, "examples": examples}
    if not runs:
        raise ValueError(f"No training results in {folder}")
    for seed, pair in runs.items():
        if pair.keys() != {"uniform", "warmup"}:
            raise ValueError(f"Need both schedules for seed {seed}")
        for a, b in zip(pair["uniform"]["examples"], pair["warmup"]["examples"]):
            for panel in ("known", "novel"):
                if any(a[panel][k] != b[panel][k] for k in ("prompt", "answer")):
                    raise ValueError(f"Mismatched probes for seed {seed}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(shared, indent=2) + "\n")
    with (out / "curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=curves[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(curves)
    template = Path(__file__).with_name("replay.html").read_text()
    data = {"config": shared, "steps": steps, "runs": runs}
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "replay.html").write_text(template.replace("/*RUN_DATA*/", raw))
    print(f"Saved {len(runs)} pairs in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    export(args.runs, args.out)
