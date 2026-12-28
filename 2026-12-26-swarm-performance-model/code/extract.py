"""Convert one completed private run into numeric tables. No generated text leaves the run."""

import argparse
import csv
import json
from pathlib import Path

from bench import config, load, save
from lab import rows, tokens, usage_events


def csv_out(path, records):
    if not records:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def extract(pair, out):
    if not (pair / "done.json").exists():
        raise ValueError("incomplete replays")
    out.mkdir(exist_ok=True, parents=True)
    plan = load(pair / "plan.json")
    run = {
        k: plan[k]
        for k in (
            "random_seed",
            "order",
            "blocks",
            "seconds",
            "cap",
            "workers",
            "model",
            "cli",
            "version",
        )
    }
    ref = load(pair / "frozen/state/reference.json")
    run["baseline_dev_ms"] = [r["wall_ms"] for r in ref["runs"]]
    run["arms"] = {}
    trials = []
    forecasts = []
    for arm in ("control", "prediction"):
        folder = pair / arm
        meta = load(folder / "meta.json")
        result = load(folder / "result.json")
        events = usage_events(folder)
        choice = result["choice"]
        counts = tokens(events)
        assert counts == result["usage"]["total"]
        assert result["usage"]["models"] == [plan["cli"]]
        run["arms"][arm] = {
            "selected": choice["trial"],
            "elapsed_s": result["elapsed_s"],
            "usage": counts,
            "workers": len(result["usage"]["agents"]) - 1,
            "submissions": [
                {k: s[k] for k in ("trial", "elapsed_s")} for s in rows(folder / "choices.jsonl")
            ],
        }
        history = rows(folder / "trials.jsonl")
        for t in history:
            usage = tokens(e for e in events if e["time"] <= t["time_ms"])
            options = config(t["config"])
            options["env"] = json.dumps(options["env"], sort_keys=True, separators=(",", ":"))
            trials.append(
                dict(
                    arm=arm,
                    trial=t["trial"],
                    suite=t["split"],
                    queued_s=t["queued_s"],
                    start_s=t["start_s"],
                    elapsed_s=t["elapsed_s"],
                    valid=int(t["valid"]),
                    in_budget=int(t["in_budget"]),
                    ms=t.get("wall_ms"),
                    total=usage["total"],
                    excluding_hits=usage["total"] - usage.get("inputCacheRead", 0),
                    **options,
                )
            )
        # This layout is specific to what the prediction workers built in the original pair.
        path = folder / "work/forecasts.jsonl"
        if arm == "prediction" and path.is_file() and not path.is_symlink():
            pending = rows(path)
            for t in history:
                queue = meta["start_ms"] / 1000 + t["queued_s"]
                matches = [
                    p
                    for p in pending
                    if p["config"] == t["config"]
                    and p["label"] == t["label"]
                    and p["suite"] == t["split"]
                    and p["ts"] <= queue
                ]
                if not matches:
                    continue
                p = max(matches, key=lambda p: p["ts"])
                pending.remove(p)
                seen = [
                    s
                    for s in history
                    if s["valid"]
                    and s["split"] == t["split"]
                    and s["config"]["engine"] == t["config"]["engine"]
                    and s["time_ms"] / 1000 < p["ts"]
                ]
                forecasts.append(
                    {
                        "trial": t["trial"],
                        "predicted_ms": float(p["predicted_ms"]),
                        "before_queue_ms": round(1000 * (queue - p["ts"]), 2),
                        "prior_trial": seen[-1]["trial"] if seen else None,
                    }
                )
    requests = []
    for i, block in enumerate(plan["blocks"]):
        for order, key in enumerate(block):
            r = load(pair / "heldout" / f"{i}-{key}.json")
            if key in run["arms"]:
                assert r["config"] == load(pair / key / "result.json")["choice"]["config"]
            else:
                assert r["config"] == config({"engine": key})
            for sample in r["samples"]:
                requests.append(
                    {
                        "block": i + 1,
                        "position": order + 1,
                        "condition": key,
                        "input_tokens": sample["n"],
                        "wall_ms": sample["wall_ms"],
                        "prefill_ms": sample["prefill_ms"],
                        "decode_ms": sample["decode_ms"],
                        "correct": int(sample["correct"]),
                        "start_temp_c": r["start_sensor"]["temp_c"],
                        "end_temp_c": sample["sensor"]["temp_c"],
                    }
                )
    save(out / "design.json", run)
    csv_out(out / "trials.csv", trials)
    csv_out(out / "forecasts.csv", forecasts)
    csv_out(out / "requests.csv", requests)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pair", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    extract(a.pair, a.out)
