"""Isolated swarms and incoming readers share a serialized scorer."""

import collections
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import socketserver
import stat
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import bench as b
from bench import ROOT, STATE, load, save
from isolate import MODEL, agent_cmd, init_home, relays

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


OPENING = {"D": "docs", "G": "generate", "S": "burst"}
MIXES = ("city", "batch")


def stripped(t):
    return {k: v for k, v in b.public(t).items() if k not in ("forecast", "time_ms", "error")}


def snapshot(src, dst):
    dst.mkdir()
    size = 0
    skipped = 0
    if src.is_symlink() or not src.is_dir():
        return {"bytes": 0, "skipped": 1}
    for parent, dirs, files in os.walk(src, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and not (Path(parent) / d).is_symlink()
        )
        for name in sorted(files):
            f = Path(parent) / name
            if name.startswith(".") or f.suffix.lower() not in (
                ".md",
                ".txt",
                ".py",
                ".json",
                ".jsonl",
                ".csv",
                ".tsv",
                ".sh",
                ".toml",
                ".yaml",
                ".yml",
                ".r",
                ".js",
                ".log",
            ):
                skipped += 1
                continue
            try:
                if not stat.S_ISREG(f.lstat().st_mode) or f.stat().st_size + size > 262144:
                    skipped += 1
                    continue
                data = f.read_bytes()
                data.decode("utf8")
                out = dst / f.relative_to(src)
                out.parent.mkdir(exist_ok=True, parents=True)
                out.write_bytes(data)
                size += len(data)
            except (UnicodeError, OSError):
                skipped += 1
    return {"bytes": size, "skipped": skipped}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(5)
        try:
            out = self.server.handle_query(json.loads(self.rfile.readline(8192)))
        except Exception as e:
            out = {"error": str(e)[:300]}
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(json.dumps(out).encode() + b"\n")


class Queue(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, run, bridge, seconds, role, arm, pilot=False):
        self.run = run
        self.role = role
        self.arm = arm
        self.pilot = pilot
        self.cap = 4 if pilot else 72
        self.nopen = 1 if pilot else 3
        self.meta = threading.RLock()
        self.busy = threading.Lock()
        self.pending = {}
        self.start = time.monotonic()
        self.deadline = self.start + seconds
        self.phase = "search" if role == "team" else "decide"
        self.done = threading.Event()
        super().__init__(str(bridge / "score"), Handler)

    def now(self):
        return round(time.monotonic() - self.start, 3)

    def trials(self):
        return rows(self.run / "trials.jsonl")

    def status(self):
        with self.meta:
            info = dict(
                phase=self.phase,
                elapsed_s=self.now(),
                left_s=max(0, round(self.deadline - time.monotonic(), 2)),
                decided=(self.run / "decision.json").exists(),
            )
            if self.role == "team":
                ts = self.trials()
                info.update(
                    trial_limit=self.cap,
                    completed=len(ts),
                    outstanding=list(self.pending),
                    opening_remaining={
                        k: max(0, self.nopen - sum(t["worker"] == k for t in ts)) for k in OPENING
                    },
                    selected=(rows(self.run / "choices.jsonl") or [{}])[-1].get("trial"),
                )
            if self.phase == "decide":
                info["task"] = (ROOT / "MIXES.md").read_text()
            return info

    def freeze(self):
        with self.meta:
            if self.phase == "decide":
                return self.status()
            if self.pending:
                raise ValueError("Wait for outstanding trials to return")
            ts = self.trials()
            valid = [t for t in ts if t["valid"] and t["split"] == "dev" and t["in_budget"]]
            selected = (rows(self.run / "choices.jsonl") or [{}])[-1].get("trial")
            if not selected and valid:
                selected = min(valid, key=lambda t: t["wall_ms"])["trial"]
            save(self.run / "history.json", [stripped(t) for t in ts])
            details = snapshot(self.run / "work/share", self.run / "frozen")
            save(self.run / "freeze.json", dict(**details, elapsed_s=self.now(), selected=selected))
            self.phase = "decide"
            self.deadline = time.monotonic() + (90 if self.pilot else 120)
            return self.status()

    def handle_query(self, q):
        op = q["op"]
        with self.meta:
            if op == "status":
                return self.status()
            if op == "history":
                return (
                    [stripped(t) for t in self.trials()]
                    if self.role == "team"
                    else load(self.run / "history.json")
                )
            if self.done.is_set() or time.monotonic() >= self.deadline:
                raise TimeoutError("Time over for this phase, check status")
            if op == "decide":
                if self.phase != "decide":
                    raise ValueError("Freeze the team first")
                x = q["policies"]
                if type(x) != dict or set(x) != set(MIXES):
                    raise ValueError("Need city and batch policies")
                choice = {m: b.config(x[m]) for m in MIXES}
                save(self.run / "decision.json", choice)
                append(self.run / "decisions.jsonl", dict(at=self.now(), policies=choice))
                return {"accepted": choice}
            if self.role != "team":
                raise ValueError("No benchmark access")
            if op == "freeze":
                return self.freeze()
            if self.phase != "search":
                raise ValueError("Search is over, use bench status")
            ts = self.trials()
            if op == "submit":
                n = q["trial"]
                if type(n) != int or not any(
                    t["trial"] == n and t["valid"] and t["split"] == "dev" and t["in_budget"]
                    for t in ts
                ):
                    raise ValueError("Choose a valid dev trial")
                append(self.run / "choices.jsonl", dict(trial=n, elapsed_s=self.now()))
                return self.status()
            if (
                op != "run"
                or q["suite"] not in ("dev", *OPENING.values())
                or q["worker"] not in OPENING
            ):
                raise ValueError("Unknown command or suite")
            owner = q["worker"]
            suite = q["suite"]
            c = b.config(q["config"])
            forecast = q.get("forecast")
            if forecast is not None and (
                type(forecast) not in (float, int)
                or not math.isfinite(forecast)
                or not 0 < forecast < 1e6
            ):
                raise ValueError("Invalid forecast")
            if (self.arm == "P" or self.pilot) and forecast is None:
                raise ValueError("Include a numerical --forecast in ms")
            if len(ts) < self.nopen * 3:
                num = sum(t["worker"] == owner for t in ts)
                if num >= self.nopen:
                    raise ValueError("Wait for the other opening workers")
                if suite != OPENING[owner] or (num == 0 and c != b.DEFAULT):
                    raise ValueError("Use assigned opening trace, first policy must be {}")
            if suite == "dev" and not any(t["split"] == "dev" for t in ts) and c != b.DEFAULT:
                raise ValueError("First mixed dev must use {}")
            if len(ts) + len(self.pending) >= self.cap:
                raise ValueError("Trial cap reached")
            if owner in self.pending or (suite, c) in self.pending.values():
                raise ValueError("Already in flight")
            if not q.get("repeat") and any(t["config"] == c and t["split"] == suite for t in ts):
                raise ValueError("Already tested, use --repeat if intended")
            requested = self.now()
            self.pending[owner] = (suite, c)
            append(
                self.run / "requests.jsonl",
                dict(worker=owner, split=suite, config=c, forecast=forecast, queued_s=requested),
            )
        try:
            with self.busy:
                left = self.deadline - time.monotonic()
                if self.done.is_set() or left < 4:
                    raise TimeoutError("Budget over")
                n = 1 + len(self.trials())
                rec = dict(
                    trial=n,
                    worker=owner,
                    forecast=forecast,
                    queued_s=requested,
                    start_s=self.now(),
                    config=c,
                    split=suite,
                )
                try:
                    rec.update(
                        b.evaluate(c, suite, self.run / f"trial-{n:03d}.log", limit=min(50, left))
                    )
                except Exception as exc:
                    rec.update(valid=False, error=str(exc)[:400])
                rec.update(
                    elapsed_s=self.now(),
                    time_ms=time.time_ns() // 1000000,
                    in_budget=time.monotonic() <= self.deadline and not self.done.is_set(),
                )
                with self.meta:
                    append(self.run / "trials.jsonl", rec)
                return dict(stripped(rec), left_s=self.status()["left_s"])
        finally:
            with self.meta:
                self.pending.pop(owner, None)


def material(run, role, arm, pilot):
    init_home(run / "home")
    w = run / "work"
    w.mkdir()
    save(w / "default.json", b.DEFAULT)
    save(w / "options.json", b.OPTIONS)
    save(w / "traces.json", {k: b.TRACES[k] for k in (*OPENING.values(), "dev")})
    shutil.copyfile(ROOT / "TASK.md", w / "TASK.md")
    if role == "team":
        (w / "share").mkdir()
        seconds = 210 if pilot else 1320
        if pilot:
            prompt = (ROOT / "PILOT.md").read_text()
        else:
            prompt = (ROOT / "COMMON.md").read_text()
            if arm in ("J", "P"):
                prompt += (ROOT / "JOURNAL.md").read_text()
            if arm == "P":
                prompt += (ROOT / "PREDICT.md").read_text()
            prompt = prompt.replace(
                "@BUDGET@",
                "The measurement budget is 1320 seconds (22 minutes) or 72 trials maximum. Plan to freeze well before the timer expires.",
            ).replace("@DECIDE@", "120")
        (w / "BRIEF.md").write_text(prompt)
    else:
        team = run.parent / "team"
        seconds = 180
        for target in [run, w]:
            shutil.copyfile(team / "history.json", target / "history.json")
        shutil.copyfile(ROOT / "MIXES.md", w / "MIXES.md")
        if role == "files":
            shutil.copytree(team / "frozen", w / "share")
        else:
            (w / "share").mkdir()
        prompt = (ROOT / "READER.md").read_text().replace("@TIME@", str(seconds))
        assert not (run / "home/sessions").exists()
        assert all(not (set(t) & {"forecast", "error", "text"}) for t in load(w / "history.json"))
        files = {
            str(f.relative_to(w / "share")): digest(f)
            for f in (w / "share").rglob("*")
            if f.is_file()
        }
        if role == "table":
            assert not files
        save(
            run / "view.json",
            dict(
                table_sha=digest(w / "history.json"),
                files=files,
                common={p.name: digest(p) for p in w.iterdir() if p.is_file()},
            ),
        )
    (run / "prompt.txt").write_text(prompt)
    return prompt, seconds


QUOTA = re.compile(
    r'quota(?:[^\n]{0,55}(?:exceed|exhaust|reached|deplet|insufficient|limit|reset))|(?:exceed|exhaust|deplet|insufficient)[^\n]{0,50}quota|usage[ _-]limit (?:exceed|reach)|usage_limit_exceeded|(?:hit|reached) (?:your |the )?(?:weekly |monthly |daily |session )?(?:usage )?limit|(?:status|http|code)[ =:"]+429\b|too many requests|rate[_ -]?limit[_ -]?(?:reached|exceeded)|余额不足|额度不足',
    re.I,
)


def quota(run):
    for path in (run / "stderr.log", run / "home/logs/kimi-code.log", run / "stream.jsonl"):
        if not path.exists():
            continue
        data = path.read_text(errors="replace")[-48000:]
        if QUOTA.search(data):
            return True
    for p in (run / "home/sessions").rglob("wire.jsonl"):
        with p.open("rb") as f:
            f.seek(max(0, p.stat().st_size - 32000))
            tail = f.read().decode("utf8", "replace")
        if any(
            ("error" in x.lower() or "retry" in x.lower()) and QUOTA.search(x)
            for x in tail.splitlines()
        ):
            return True
    return False


def launch(folder, role, arm, pilot=False):
    run = folder / role
    run.mkdir(mode=0o700)
    prompt, seconds = material(run, role, arm, pilot)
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
        cmd = agent_cmd(
            run, bridge, seconds + (120 if role == "team" else 0), 3 if role == "team" else 1, argv
        )
        if role != "team":
            cmd[cmd.index("KIMI_CODE_SWARM") + 1] = "0"
        with (
            relays(bridge),
            (run / "stream.jsonl").open("wb") as stdout,
            (run / "stderr.log").open("wb") as stderr,
        ):
            q = Queue(run, bridge, seconds, role, arm, pilot)
            threading.Thread(target=q.serve_forever, daemon=True).start()
            save(
                run / "meta.json",
                dict(
                    arm=arm,
                    role=role,
                    seconds=seconds,
                    started=stamp(),
                    start_ms=time.time_ns() // 1000000,
                    model=MODEL,
                ),
            )
            print(stamp(), "start", arm, role, flush=True)
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
            stop = "exit"
            try:
                while p.poll() is None:
                    if quota(run):
                        stop = "quota"
                        break
                    if time.monotonic() >= q.deadline:
                        if q.phase == "search":
                            if not q.pending:
                                q.freeze()
                        else:
                            stop = "time limit"
                            break
                    try:
                        p.wait(timeout=0.5)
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
            if quota(run):
                stop = "quota"
            summary = dict(
                elapsed_s=elapsed,
                finished=stamp(),
                stop=stop,
                exit=p.returncode,
                usage=account(run),
                trials=len(q.trials()),
                decided=(run / "decision.json").exists(),
            )
            save(run / "result.json", summary)
            print(
                stamp(),
                arm,
                role,
                "finished",
                elapsed,
                stop,
                summary["trials"],
                "decision",
                summary["decided"],
                "agents",
                len(summary["usage"]["agents"]),
                "tokens",
                summary["usage"]["total"]["total"],
                flush=True,
            )
            return summary


def run_arm(folder, arm, order, pilot=False):
    folder.mkdir(exist_ok=True)
    for role in ["team"] + order:
        path = folder / role
        r = (
            load(path / "result.json")
            if (path / "result.json").exists()
            else launch(folder, role, arm, pilot)
        )
        if r["stop"] == "quota":
            save(STATE / "paused-quota.json", dict(arm=arm, role=role, at=stamp(), run=folder.name))
            raise SystemExit("Quota or rate limit detected, paused")
        if r["exit"] != 0 and r["stop"] == "exit" and not r["decided"]:
            raise RuntimeError(f"{arm} {role} CLI stopped before decision")
        if not r["decided"] and pilot:
            raise RuntimeError("Pilot decision missing")
        if not r["usage"]["total"]["requests"] or r["usage"]["models"] != [MODEL]:
            raise RuntimeError("Check usage")
        if role == "team":
            trials = rows(path / "trials.jsonl")
            if len(r["usage"]["agents"]) != 4 or len(trials) < (4 if pilot else 10):
                raise RuntimeError("Check swarm deployment")
            if not (path / "freeze.json").is_file():
                raise RuntimeError("No snapshot")
            if (arm == "P" or pilot) and (
                not all(t["forecast"] for t in trials) or not load(path / "freeze.json")["bytes"]
            ):
                raise RuntimeError("Missing forecasts")
        elif len(r["usage"]["agents"]) != 1:
            raise RuntimeError("Reader launched extra agents")
    a = load(folder / "files/view.json")
    bview = load(folder / "table/view.json")
    assert a["common"] == bview["common"] and not bview["files"]
    assert digest(folder / "files/prompt.txt") == digest(folder / "table/prompt.txt")
    assert a["table_sha"] == digest(folder / "team/history.json")
    if pilot:
        assert len(a["files"]) >= 3


def calibration():
    result = {}
    for mix in ("burst", "docs"):
        cells = []
        for j in (0, 1):
            rs = [load(STATE / f"cal_{mix}-{i}-{j}.json") for i in range(3)]
            assert all(
                r["valid"] and r["peak"] >= 2 and len({s["slot"] for s in r["samples"]}) >= 2
                for r in rs
            )
            x = [r["wall_ms"] for r in rs]
            med = statistics.median(x)
            mad = statistics.median(abs(y - med) for y in x) / med
            assert mad <= 0.025
            cells.append(dict(values=x, median=med, mad=mad))
        fast, slow = cells[::-1] if mix == "burst" else cells
        assert all(x < y for x, y in zip(fast["values"], slow["values"], strict=True))
        gap = 1 - fast["median"] / slow["median"]
        assert gap >= 0.1
        result[mix] = dict(eager=cells[0], guard=cells[1], gap=gap)
    return result


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    with (STATE / "hardware.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STATE / "paused-quota.json").exists():
            raise SystemExit("Paused for quota")
        summary = calibration()
        save(STATE / "calibration.json", summary)
        if sys.argv[1] == "pilot":
            run_arm(RUNS / sys.argv[2], "pilot", ["table", "files"], True)
        else:
            print(summary)
