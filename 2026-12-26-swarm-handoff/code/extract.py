"""Export numeric data only, keeping conversations, text, session IDs and logs private."""

import argparse
import csv
from pathlib import Path

from bench import DEFAULT, load, save
from lab import MIXES, digest, rows, stripped, tokens, usage_events
from study import ARMS, ROLES


def write(path, data):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def coverage(arm):
    d = arm / "team"
    views = [load(arm / role / "view.json") for role in ["table", "files"]]
    assert views[0]["common"] == views[1]["common"]
    assert digest(d / "history.json") == views[0]["table_sha"] == views[1]["table_sha"]
    assert digest(arm / "table/prompt.txt") == digest(arm / "files/prompt.txt")
    assert not views[0]["files"]
    frozen = d / "frozen"
    assert views[1]["files"] == {
        str(p.relative_to(frozen)): digest(p) for p in frozen.rglob("*") if p.is_file()
    }
    assert load(d / "history.json") == [stripped(t) for t in rows(d / "trials.jsonl")]
    return len(views[1]["files"])


def extract(path, out):
    assert (path / "done.json").is_file()
    out.mkdir(exist_ok=True, parents=True)
    plan = load(path / "plan.json")
    design = {
        k: plan[k]
        for k in [
            "seed",
            "order",
            "readers",
            "model",
            "weights",
            "repeats",
            "penalty",
            "calibration",
        ]
    }
    design["sessions"] = {}
    trials = []
    jobs = []
    end = 0
    for a in plan["order"]:
        d = path / a
        files = coverage(d)
        for role in ["team", *plan["readers"][a]]:
            r = d / role
            result = load(r / "result.json")
            events = usage_events(r)
            total = tokens(events)
            assert total == result["usage"]["total"]
            assert len(result["usage"]["agents"]) == (4 if role == "team" else 1)
            start = load(r / "meta.json")["start_ms"]
            assert start >= end - 10
            end = start + result["elapsed_s"] * 1000
            s = dict(
                usage=total,
                agents=len(result["usage"]["agents"]),
                elapsed_s=result["elapsed_s"],
                decided=result["decided"],
                decision_s=(rows(r / "decisions.jsonl") or [{}])[-1].get("at"),
                stop=result["stop"],
                files=files if role == "files" else 0,
            )
            design["sessions"][a + "_" + role] = s
            if role != "team":
                continue
            s.update(load(r / "freeze.json"))
            s["freeze_s"] = s.pop("elapsed_s")
            s["elapsed_s"] = result["elapsed_s"]
            s["submissions"] = rows(r / "choices.jsonl")
            requests = rows(r / "requests.jsonl")
            for t in rows(r / "trials.jsonl"):
                assert set(t["config"]) == set(DEFAULT)
                assert any(
                    all(
                        t[k] == req[k]
                        for k in ("config", "worker", "split", "forecast", "queued_s")
                    )
                    for req in requests
                )
                counts = tokens(e for e in events if e["time"] <= t["time_ms"])
                trials.append(
                    dict(
                        arm=a,
                        trial=t["trial"],
                        worker=t["worker"],
                        suite=t["split"],
                        queued_s=t["queued_s"],
                        start_s=t["start_s"],
                        elapsed_s=t["elapsed_s"],
                        valid=int(t["valid"]),
                        in_budget=int(t["in_budget"]),
                        mean_ms=t.get("wall_ms"),
                        span_ms=t.get("span_ms"),
                        peak=t.get("peak"),
                        forecast_ms=t.get("forecast"),
                        tokens=counts["total"],
                        excluding_hits=counts["total"] - counts.get("inputCacheRead", 0),
                        **t["config"],
                    )
                )
                for j in t.get("samples", []):
                    jobs.append(job(a, t["trial"], t["split"], None, j))
    folder = path / "replays"
    schedule = load(folder / "schedule.json")
    design["schedule"] = schedule
    replays = []
    for m in MIXES:
        s = schedule[m]
        for a in ARMS:
            for role in ROLES:
                pf = path / a / role / "decision.json"
                i = s["tags"][a + "_" + role]
                if pf.exists():
                    assert load(pf)[m] == s["configs"][i]
                else:
                    assert i is None
        for block, order in enumerate(s["order"]):
            for pos, i in enumerate(order):
                t = load(folder / f"{m}-{block}-{i}.json")
                assert t["position"] == pos and t["config"] == s["configs"][i]
                replays.append(
                    dict(
                        mix=m,
                        block=block,
                        index=i,
                        position=pos,
                        valid=int(t["valid"]),
                        mean_ms=t.get("wall_ms"),
                        span_ms=t.get("span_ms"),
                        peak=t.get("peak"),
                        temp_c=t.get("start_sensor", {}).get("temp_c"),
                    )
                )
                for j in t.get("samples", []):
                    jobs.append(job("replay", i, m, block, j))
    save(out / "design.json", design)
    write(out / "trials.csv", trials)
    write(out / "replays.csv", replays)
    write(out / "jobs.csv", jobs)


def job(a, trial, m, block, s):
    fields = (
        "index",
        "kind",
        "n",
        "out",
        "at",
        "dispatch",
        "end",
        "latency_ms",
        "slot",
        "prefill",
        "decode",
        "complete",
        "correct",
    )
    return dict(arm=a, trial_or_policy=trial, suite=m, block=block, **{k: s[k] for k in fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extract(args.run, args.out)
