"""Team controller. Only this process can see both arms, trials and held-out data."""

import argparse
import collections
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
import shutil
import socketserver
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import bench as b
from bench import ROOT, STATE, save
from isolate import MODEL, agent_cmd, init_home, probe, relays

RUNS = ROOT / "runs"


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def append(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f, flush=True)


def rows(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def usage_events(run):
    events = []
    for file in sorted((run / "home" / "sessions").rglob("wire.jsonl")):
        for line in file.open():
            if "usage.record" not in line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "usage.record":
                events.append(e)
    return sorted(events, key=lambda e: e["time"])


def tokens(events):
    events = list(events)
    t = collections.Counter()
    for e in events:
        t.update(e["usage"])
    total = sum(t[k] for k in ("inputOther", "inputCacheRead", "inputCacheCreation", "output"))
    return dict(t, total=total, requests=len(events))


def account(run):
    events = usage_events(run)
    agents = sorted({e["agentId"] for e in events})
    return {
        "total": tokens(events),
        "agents": {k: tokens(e for e in events if e["agentId"] == k) for k in agents},
        "models": sorted({e["model"] for e in events}),
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entry(run, n):
    return next(t for t in rows(run / "trials.jsonl") if n == t["trial"])


def qualified(row):
    return row.get("valid") and row.get("split") == "dev" and row["in_budget"]


def preferred(run):
    valid = [x for x in rows(run / "trials.jsonl") if qualified(x)]
    if not valid:
        return None
    choices = rows(run / "choices.jsonl")
    if choices:
        return entry(run, choices[-1]["trial"])
    return min(valid, key=lambda t: t["wall_ms"])


class Queue(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, run, bridge, seconds, cap):
        self.run = run
        self.cap = cap
        self.busy = threading.Lock()
        self.meta = threading.Lock()
        self.pending = 0
        self.start = time.monotonic()
        self.deadline = self.start + seconds
        self.done = threading.Event()
        super().__init__(str(bridge / "score"), Handler)

    def now(self):
        return round(time.monotonic() - self.start, 3)

    def status(self):
        return {
            "elapsed_s": self.now(),
            "left_s": max(0, round(self.deadline - time.monotonic(), 2)),
            "trial_limit": self.cap,
            "completed": len(rows(self.run / "trials.jsonl")),
            "outstanding": self.pending,
            "selected": (rows(self.run / "choices.jsonl") or [{}])[-1].get("trial"),
        }

    def handle_query(self, q):
        if q["op"] == "status":
            return self.status()
        if q["op"] == "history":
            return [b.public(t) if "samples" in t else t for t in rows(self.run / "trials.jsonl")]
        if q["op"] == "submit":
            n = q["trial"]
            if type(n) != int or not any(
                t["trial"] == n and qualified(t) for t in rows(self.run / "trials.jsonl")
            ):
                raise ValueError("Choose a completed, correct dev trial")
            with self.meta:
                if time.monotonic() > self.deadline or self.done.is_set():
                    raise TimeoutError("Budget over")
                append(
                    self.run / "choices.jsonl",
                    {"trial": n, "elapsed_s": self.now(), "time_ms": time.time_ns() // 1000000},
                )
            return self.status()
        if q["op"] != "run" or q["suite"] not in ("dev", "short", "long"):
            raise ValueError("Unknown command or suite")
        c = b.config(q["config"])
        if type(q["label"]) != str or len(q["label"]) > 120:
            raise ValueError("label exceeds 120 characters")
        requested = self.now()
        with self.meta:
            if self.pending >= 5:
                raise ValueError("Queue full")
            self.pending += 1
        try:
            with self.busy:
                left = self.deadline - time.monotonic()
                if self.done.is_set() or left < 3:
                    raise TimeoutError("Budget over")
                n = 1 + len(rows(self.run / "trials.jsonl"))
                if n > self.cap:
                    raise ValueError("Trial cap reached")
                rec = {
                    "trial": n,
                    "label": q["label"],
                    "queued_s": requested,
                    "start_s": self.now(),
                    "config": c,
                    "split": q["suite"],
                }
                try:
                    rec.update(
                        b.evaluate(
                            c, q["suite"], self.run / f"trial-{n:03d}.log", limit=min(85, left)
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - Count all failed attempts against the budget.
                    rec.update(valid=False, error=str(exc)[:500])
                rec.update(
                    elapsed_s=self.now(),
                    time_ms=time.time_ns() // 1000000,
                    in_budget=time.monotonic() <= self.deadline and not self.done.is_set(),
                )
                with self.meta:
                    append(self.run / "trials.jsonl", rec)
                return dict(
                    b.public(rec) if "samples" in rec else rec, left_s=self.status()["left_s"]
                )
        finally:
            with self.meta:
                self.pending -= 1


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(5)
        try:
            out = self.server.handle_query(json.loads(self.rfile.readline(8192)))
        except Exception as e:  # noqa: BLE001 - Return request errors over the socket.
            out = {"error": str(e)[:500]}
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(json.dumps(out).encode() + b"\n")


def material(run, seconds, cap, workers, arm):
    init_home(run / "home")
    work = run / "work"
    work.mkdir()
    save(work / "default.json", b.DEFAULT)
    save(
        work / "schema.json",
        {"integer_bounds": b.RANGES, "cache_types": b.CACHE, "env_flags": b.FLAGS},
    )
    shutil.copyfile(ROOT / "TASK.md", work / "TASK.md")
    if (STATE / "reference.json").exists():
        shutil.copyfile(STATE / "reference.json", work / "reference.json")
    if arm == "pilot":
        prompt = (ROOT / "PILOT.md").read_text()
    else:
        prompt = (ROOT / "COMMON.md").read_text()
        if arm == "prediction":
            prompt += "\n" + (ROOT / "PREDICTION.md").read_text()
    for key, value in {"SECONDS": seconds, "WORKERS": workers, "CAP": cap}.items():
        prompt = prompt.replace("@" + key + "@", str(value))
    (work / "BRIEF.md").write_text(prompt)
    (run / "prompt.txt").write_text(prompt)
    return prompt


def launch(run, arm, seconds, cap, workers):
    run.mkdir(mode=0o700)
    prompt = material(run, seconds, cap, workers, arm)
    with tempfile.TemporaryDirectory(dir=STATE) as tmp:
        bridge = Path(tmp)
        argv = [
            "/cli/kimi",
            "-m",
            MODEL,
            "--skills-dir",
            "/empty",
            "--output-format",
            "stream-json",
            "-p",
            prompt,
        ]
        cmd = agent_cmd(run, bridge, seconds, workers, argv)
        with (
            relays(bridge),
            (run / "stream.jsonl").open("wb") as stdout,
            (run / "stderr.log").open("wb") as stderr,
        ):
            q = Queue(run, bridge, seconds, cap)
            thread = threading.Thread(target=q.serve_forever, daemon=True)
            thread.start()
            started = stamp()
            save(
                run / "meta.json",
                {
                    "arm": arm,
                    "seconds": seconds,
                    "cap": cap,
                    "workers": workers,
                    "started": started,
                    "start_ms": time.time_ns() // 1000000,
                    "model": MODEL,
                },
            )
            print(stamp(), "start", arm, run, flush=True)
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
            stop = "exit"
            try:
                while p.poll() is None:
                    if time.monotonic() >= q.deadline:
                        stop = "time limit"
                        break
                    try:
                        p.wait(timeout=min(1, max(0.01, q.deadline - time.monotonic())))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                q.done.set()
                elapsed = q.now()
                if p.poll() is None:
                    p.terminate()
                try:
                    p.wait(4)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                q.shutdown()
                q.server_close()
                with q.busy:
                    pass
            summary = {
                "elapsed_s": elapsed,
                "finished": stamp(),
                "stop": stop,
                "exit": p.returncode,
                "usage": account(run),
                "trials": q.status()["completed"],
                "choice": preferred(run),
            }
            save(run / "result.json", summary)
            print(
                stamp(),
                arm,
                "finished",
                elapsed,
                stop,
                summary["trials"],
                summary["usage"],
                flush=True,
            )
            return summary


def validate():
    b.verify()
    probe()
    b.fixtures()
    d = STATE / "validation"
    d.mkdir(exist_ok=True)
    public = []
    for i, (engine, split) in enumerate(
        [
            ("rocm", "dev"),
            ("hip", "dev"),
            ("vulkan", "dev"),
            ("rocm", "hidden"),
            ("hip", "hidden"),
            ("rocm", "dev"),
            ("hip", "dev"),
            ("rocm", "dev"),
            ("hip", "dev"),
        ]
    ):
        r = b.evaluate({"engine": engine}, split, d / f"{i}.log", reverse=i in (5, 6))
        save(d / f"{i}.json", r)
        print(stamp(), engine, split, r["wall_ms"], r["valid"], flush=True)
        if not r["valid"] and engine != "vulkan":
            raise RuntimeError("Baseline quality failed")
        if split == "dev" and engine == "rocm":
            public.append(b.public(r))
    save(
        STATE / "reference.json",
        {"default_ms": statistics.median(r["wall_ms"] for r in public), "runs": public},
    )


@contextlib.contextmanager
def exclusive():
    with (STATE / "hardware.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["validate", "pilot", "pair", "rescore"])
    parser.add_argument("name", nargs="?", default="pair01")
    a = parser.parse_args()
    if not a.name.isalnum():
        raise SystemExit("alphanumeric run name required")
    with exclusive():
        if a.mode == "validate":
            validate()
        elif a.mode == "pilot":
            launch(RUNS / a.name, "pilot", 180, 4, 2)
        else:
            from experiment import pair, rescore

            if a.mode == "pair":
                pair(RUNS / a.name)
            else:
                rescore(RUNS / a.name)
