"""Recalculate all comparisons using only the compact, numeric tables."""

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = "CJP"
MIXES = ["city", "batch"]
ROLES = ["team", "table", "files"]
DEFAULT = {"slots": 2, "ubatch": 512, "continuous": True, "priority": "fifo", "grace_ms": 0}


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def usage(session):
    t = session["usage"]
    assert t["total"] == sum(
        t.get(k, 0) for k in ["inputOther", "output", "inputCacheRead", "inputCacheCreation"]
    )
    return dict(
        calls=t["requests"],
        total=t["total"],
        uncached=t["total"] - t.get("inputCacheRead", 0),
        seconds=session["elapsed_s"],
    )


def mark(t):
    if t is None:
        return None
    return dict(
        trial=int(t["trial"]),
        ms=float(t["mean_ms"]),
        seconds=float(t["elapsed_s"]),
        tokens=int(t["tokens"]),
        uncached=int(t["excluding_hits"]),
    )


def config(t):
    return {k: type(v)(t[k]) if k != "continuous" else t[k] == "True" for k, v in DEFAULT.items()}


def closest_earlier(trials, target):
    def rank(t):
        differences = sum(t[k] != target[k] for k in DEFAULT)
        return differences, -float(t["elapsed_s"])

    eligible = (
        t
        for t in trials
        if t["arm"] == target["arm"]
        and t["suite"] == target["suite"]
        and t["valid"] == t["in_budget"] == "1"
        and float(t["elapsed_s"]) < float(target["queued_s"])
    )
    return min(eligible, key=rank, default=None)


def forecast_baseline(trials):
    """Compare both predictions on the same trials, excluding cold starts."""
    paired = []
    for t in trials:
        if not t["forecast_ms"] or t["valid"] != "1" or t["in_budget"] != "1":
            continue
        closest = closest_earlier(trials, t)
        if closest is None:
            continue
        observed = float(t["mean_ms"])
        paired.append(
            (
                100 * abs(float(t["forecast_ms"]) / observed - 1),
                100 * abs(float(closest["mean_ms"]) / observed - 1),
            )
        )
    if not paired:
        return None
    return {
        "n": len(paired),
        "forecast_median_ape": st.median(a for a, _ in paired),
        "closest_median_ape": st.median(b for _, b in paired),
    }


def summary(out):
    design = json.loads((out / "design.json").read_text())
    trials = read(out / "trials.csv")
    jobs = read(out / "jobs.csv")
    replays = read(out / "replays.csv")
    sessions = design["sessions"]
    samples = defaultdict(list)
    for j in jobs:
        key = (j["arm"], j["trial_or_policy"], j["suite"], j["block"])
        assert float(j["dispatch"]) >= float(j["at"])
        assert abs(float(j["end"]) - float(j["at"]) - float(j["latency_ms"])) < 0.001
        samples[key].append(j)

    def verify(key, r):
        if r["valid"] == "0":
            return
        js = samples[key]
        assert js and all(j["correct"] == j["complete"] == "True" for j in js)
        assert abs(st.mean(float(j["latency_ms"]) for j in js) - float(r["mean_ms"])) < 0.001
        assert len(js) == dict(docs=2, generate=3, burst=6, dev=6, city=11, batch=7)[key[2]]

    for t in trials:
        verify((t["arm"], t["trial"], t["suite"], ""), t)
    for t in replays:
        verify(("replay", t["index"], t["mix"], t["block"]), t)
    data = {}
    for a in ARMS:
        ts = [t for t in trials if t["arm"] == a]
        assert len(ts) <= 72
        assert all(float(t["elapsed_s"]) <= float(u["start_s"]) for t, u in zip(ts, ts[1:]))
        assert all(
            [t["suite"] for t in ts[:9] if t["worker"] == w] == [s] * 3
            for w, s in [("D", "docs"), ("G", "generate"), ("S", "burst")]
        )
        meta = sessions[a + "_team"]
        dev = [t for t in ts if t["suite"] == "dev" and t["valid"] == t["in_budget"] == "1"]
        base = next((t for t in dev if config(t) == DEFAULT), None)
        gate = next(
            (
                t
                for t in dev
                if base
                and float(t["mean_ms"]) <= 0.9 * float(base["mean_ms"])
                and int(t["trial"]) > int(base["trial"])
            ),
            None,
        )
        best = min(dev, key=lambda t: float(t["mean_ms"]), default=None)
        pick = next((t for t in dev if int(t["trial"]) == meta["selected"]), None)
        first = next((t for t in dev if pick and config(t) == config(pick)), None)
        forecasts = [t for t in ts if t["forecast_ms"]]
        errors = [
            100 * abs(float(t["forecast_ms"]) / float(t["mean_ms"]) - 1)
            for t in forecasts
            if t["valid"] == "1"
        ]
        effort = {r: usage(sessions[a + "_" + r]) for r in ROLES}
        effort["all"] = {k: round(sum(effort[r][k] for r in ROLES), 3) for k in effort["team"]}
        info = dict(
            trials=len(ts),
            valid=sum(t["valid"] == "1" for t in ts),
            valid_dev=len(dev),
            occupied_s=round(sum(float(t["elapsed_s"]) - float(t["start_s"]) for t in ts), 3),
            freeze_s=meta["freeze_s"],
            decisions_s={r: sessions[a + "_" + r]["decision_s"] for r in ROLES},
            forecasts=len(forecasts),
            forecast_median_ape=st.median(errors) if errors else None,
            forecast_first_ten_ape=st.median(errors[:10]) if errors else None,
            forecast_last_ten_ape=st.median(errors[-10:]) if errors else None,
            submitted=mark(pick),
            earliest_test_of_submission=mark(first),
            default=mark(base),
            first_10pct=mark(gate),
            fastest=mark(best),
            effort=effort,
            files=sessions[a + "_files"]["files"],
            file_bytes=meta["bytes"],
            submitted_speedup=float(base["mean_ms"]) / float(pick["mean_ms"])
            if base and pick
            else None,
            scores={},
            gains={},
        )
        if forecasts:
            info["forecast_baseline"] = forecast_baseline(ts)
        for m in MIXES:
            sch = design["schedule"][m]
            info["scores"][m] = {}
            for r in ROLES:
                idx = sch["tags"][a + "_" + r]
                recs = [t for t in replays if t["mix"] == m and int(t["index"]) == idx]
                assert len(recs) == (design["repeats"] if idx is not None else 0)
                valid = all(t["valid"] == "1" for t in recs) and bool(recs)
                vals = [float(t["mean_ms"]) for t in recs if t["mean_ms"]]
                score = st.median(vals) if valid else design["penalty"]
                by_kind = {}
                if valid:
                    for name, types in [("documents", "D"), ("interactive", "SG")]:
                        raw = [
                            float(j["latency_ms"])
                            for j in jobs
                            if j["arm"] == "replay"
                            and j["suite"] == m
                            and int(j["trial_or_policy"]) == idx
                            and j["kind"] in types
                        ]
                        by_kind[name] = dict(n=len(raw), mean_ms=st.mean(raw))
                info["scores"][m][r] = dict(
                    class_means=by_kind,
                    index=idx,
                    valid=valid,
                    mean_ms=st.mean(vals) if vals else None,
                    values=vals,
                    score_ms=score,
                )
            x = info["scores"][m]
            info["gains"][m] = 100 * (1 - x["files"]["score_ms"] / x["table"]["score_ms"])
        info["gain_pp"] = st.mean(info["gains"].values())
        data[a] = info
    direct = {
        m: 100
        * (
            1
            - data["P"]["scores"][m]["team"]["score_ms"]
            / data["J"]["scores"][m]["team"]["score_ms"]
        )
        for m in MIXES
    }
    return dict(
        arms=data,
        forecast_minus_journal_pp=data["P"]["gain_pp"] - data["J"]["gain_pp"],
        journal_minus_free_pp=data["J"]["gain_pp"] - data["C"]["gain_pp"],
        live_forecast_vs_journal_pct=direct,
        live_average_pct=st.mean(direct.values()),
        total_tokens=sum(a["effort"]["all"]["total"] for a in data.values()),
        total_excluding_hits=sum(a["effort"]["all"]["uncached"] for a in data.values()),
        trial_count=len(trials),
        replays=len(replays),
        valid_replays=sum(r["valid"] == "1" for r in replays),
        replay_requests=sum(j["arm"] == "replay" for j in jobs),
        correct_replay_requests=sum(j["arm"] == "replay" and j["correct"] == "True" for j in jobs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path, nargs="?", default=ROOT / "results")
    args = parser.parse_args()
    print(json.dumps(summary(args.dir), indent=2, allow_nan=False))
