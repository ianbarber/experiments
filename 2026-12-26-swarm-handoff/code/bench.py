"""Serve simultaneous requests within one trial. Serialize trials across the swarm."""

import concurrent.futures as cf
import contextlib
import hashlib
import http.client
import json
import random
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
STATE = ROOT / "state"
MODEL_SHA = "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_text())


def verify():
    with (ASSETS / "model.gguf").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise RuntimeError("Wrong weights")


DEFAULT = {"slots": 2, "ubatch": 512, "continuous": True, "priority": "fifo", "grace_ms": 0}
OPTIONS = {
    "slots": [1, 2, 3, 4],
    "ubatch": [256, 512, 1024, 2048],
    "continuous": [True, False],
    "priority": ["fifo", "short", "drain"],
    "grace_ms": [0, 200, 500, 900, 1300, 1800, 2400],
}


def config(c):
    if type(c) != dict or c.keys() - DEFAULT.keys():
        raise ValueError("Unknown keys")
    c = DEFAULT | c
    for k, v in c.items():
        if type(v) != type(DEFAULT[k]) or v not in OPTIONS[k]:
            raise ValueError("Bad " + k)
    return c


def sandbox():
    return [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--symlink",
        "usr/bin",
        "/bin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--setenv",
        "HOME",
        "/tmp",
    ]


def sensor():
    hw = next(Path("/sys/class/drm/card0/device/hwmon").glob("hwmon*"))
    return {
        "temp_c": int((hw / "temp1_input").read_text()) / 1000,
        "watts": int((hw / "power1_average").read_text()) / 1e6,
    }


def command(c, folder):
    args = sandbox() + [
        "--ro-bind",
        "/sys",
        "/sys",
        "--ro-bind",
        "/opt",
        "/opt",
        "--ro-bind",
        "/etc",
        "/etc",
        "--dev-bind",
        "/dev/kfd",
        "/dev/kfd",
        "--dev-bind",
        "/dev/dri/renderD128",
        "/dev/dri/renderD128",
        "--ro-bind",
        str(ASSETS / "vulkan"),
        "/engine",
        "--ro-bind",
        str(ASSETS / "model.gguf"),
        "/model.gguf",
        "--bind",
        str(folder),
        "/sock",
        "--setenv",
        "LD_LIBRARY_PATH",
        "/engine",
        "--setenv",
        "VK_DRIVER_FILES",
        "/usr/share/vulkan/icd.d/radeon_icd.json",
        "--setenv",
        "XDG_RUNTIME_DIR",
        "/tmp",
    ]
    args += [
        "/engine/llama-server",
        "--offline",
        "-m",
        "/model.gguf",
        "--host",
        "/sock/m.sock",
        "-np",
        str(c["slots"]),
        "-c",
        str(c["slots"] * 13312),
        "--fit",
        "off",
        "--no-cache-prompt",
        "--ctx-checkpoints",
        "0",
        "--no-context-shift",
        "--threads-http",
        "8",
        "-b",
        "2048",
        "-ub",
        str(c["ubatch"]),
        "-t",
        "16",
        "-tb",
        "16",
        "-ngl",
        "99",
        "-fa",
        "auto",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "--poll",
        "50",
        "--cont-batching" if c["continuous"] else "--no-cont-batching",
    ]
    return args


@contextlib.contextmanager
def engine(c, log, deadline):
    with tempfile.TemporaryDirectory(dir=STATE) as folder, log.open("w") as out:
        p = subprocess.Popen(
            command(config(c), folder),
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )

        def request(route, data=None):
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Trial timed out")
            with contextlib.closing(http.client.HTTPConnection("localhost")) as conn:
                conn.sock = socket.socket(socket.AF_UNIX)
                conn.sock.settimeout(left)
                conn.sock.connect(str(Path(folder) / "m.sock"))
                conn.request(
                    "POST" if data else "GET",
                    route,
                    json.dumps(data) if data else None,
                    {"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                body = json.loads(response.read())
                if response.status != 200:
                    raise RuntimeError(str(body)[:250])
                return body

        try:
            while True:
                if p.poll() is not None:
                    raise RuntimeError(
                        "Server exited " + str(p.returncode) + ": " + log.read_text()[-450:]
                    )
                if time.monotonic() > deadline:
                    raise TimeoutError("Startup timed out")
                try:
                    if request("/health").get("status") == "ok":
                        break
                except (ConnectionError, FileNotFoundError, RuntimeError):
                    pass
                time.sleep(0.05)
            yield request
        finally:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def make_prompt(call, n, seed, frac, domain):
    rng = random.Random(seed)

    def tok(s, bos=False):
        return call("/tokenize", {"content": s, "add_special": bos, "parse_special": True})[
            "tokens"
        ]

    words = [
        "maple",
        "solar",
        "river",
        "cedar",
        "forest",
        "amber",
        "silver",
        "meadow",
        "violet",
        "glade",
        "quartz",
        "beacon",
        "canyon",
        "bluff",
        "delta",
        "coral",
    ]
    thing, code, site, kind, tag = domain
    target = rng.randrange(100000, 1000000)

    def entry(i):
        return f"Record {i:04d} | {rng.choice(words)} {site} | {thing} {rng.randrange(100, 999)} | {code} {rng.randrange(100000, 1000000)} | inspection complete.\n"

    pre = tok(f"<|im_start|>user\nFind the {code} of the {tag} {thing} in this {kind} log.\n", True)
    query = tok(
        f"\nEnd log. What is the {code} of the {tag} {thing}? Begin with the six digits, then write a detailed paragraph explaining the {thing} record and the {kind} process.<|im_end|>\n<|im_start|>assistant\n<think></think>The {code} is"
    )
    needle = tok(
        f"\nRecord {tag} | urgent {site} | expedited {thing} | {code} {target} | inspection complete.\n"
    )
    filler = tok("".join(entry(i) for i in range(n // 20)))
    size = n - len(pre + query + needle)
    cut = int(size * frac)
    # Split at a record boundary nearest the requested position.
    newline = tok("\n")[-1]
    cut = next((j + 1 for j in range(cut, cut + 100) if filler[j] == newline), cut)
    ids = pre + filler[:cut] + needle + filler[cut:size] + query
    if len(ids) != n:
        raise RuntimeError("wrong token count")
    return {"ids": ids, "answer": str(target), "offset": len(pre) + cut}


# Arrival times in ms. D = document, G = generation, S = short
TRACES = {
    "docs": [(0, "D"), (120, "D")],
    "generate": [(0, "G"), (80, "G"), (130, "G")],
    "burst": [(0, "S"), (10, "S"), (40, "S"), (550, "S"), (600, "S"), (650, "S")],
    "dev": [(0, "D"), (210, "S"), (260, "G"), (790, "S"), (1650, "D"), (2190, "S")],
    "cal_burst": [
        (0, "D"),
        (65, "D"),
        (250, "S"),
        (290, "S"),
        (340, "G"),
        (390, "S"),
        (450, "S"),
        (730, "S"),
        (780, "S"),
        (880, "S"),
    ],
    "cal_docs": [(0, "S"), (100, "G"), (4200, "D"), (4290, "D"), (4480, "D"), (4510, "D")],
    "city": [
        (0, "D"),
        (120, "D"),
        (310, "S"),
        (355, "S"),
        (400, "S"),
        (610, "G"),
        (870, "S"),
        (1040, "S"),
        (1260, "S"),
        (1360, "S"),
        (1390, "S"),
    ],
    "batch": [(0, "G"), (50, "S"), (170, "S"), (3920, "D"), (4070, "D"), (4180, "D"), (4360, "D")],
}
OUTPUT = {"D": 32, "G": 192, "S": 32}


def fixtures():
    verify()
    domains = [
        ("shipment", "release code", "depot", "dispatch", "PRIORITY"),
        ("repair", "work order number", "workshop", "maintenance", "FLAGGED"),
        ("document", "access code", "archive", "filing", "RESTRICTED"),
    ]
    with engine({}, STATE / "tokenizer.log", time.monotonic() + 100) as call:
        data = {}
        for j, (name, trace) in enumerate(TRACES.items()):
            data[name] = []
            for i, (ms, k) in enumerate(trace):
                n = [8192, 10240, 8192, 12288][i % 4] if k == "D" else 1024
                domain = domains[1 + (i % 2)] if name in ("city", "batch") else domains[0]
                sample = make_prompt(
                    call, n, 14200 + j * 100 + i, [0.25, 0.65, 0.4, 0.75][i % 4], domain
                )
                data[name].append(dict(**sample, at=ms, kind=k, n=n, count=OUTPUT[k]))
    save(STATE / "fixtures.json", data)


def choose(pending, active, now, c):
    if len(active) >= c["slots"]:
        return None
    ready = [
        i for i, j in pending.items() if j["at"] + (c["grace_ms"] if j["kind"] == "D" else 0) <= now
    ]
    if not ready:
        return None
    if c["priority"] == "fifo":
        return ready[0]
    i = min(ready, key=lambda i: "SGD".index(pending[i]["kind"]))
    if c["priority"] == "drain" and pending[i]["kind"] == "D" and any(k != "D" for k in active):
        return None
    return i


def evaluate(c, split, log, limit=50):
    c = config(c)
    jobs = load(STATE / "fixtures.json")[split]
    start = time.monotonic()
    before = sensor()
    with engine(c, log, start + limit) as call:

        def complete(ids, count):
            return call(
                "/completion",
                dict(
                    prompt=ids,
                    n_predict=count,
                    temperature=0,
                    seed=42,
                    ignore_eos=True,
                    cache_prompt=False,
                    return_tokens=True,
                    repeat_penalty=1.0,
                ),
            )

        complete(jobs[0]["ids"][:1024], 8)
        origin = time.monotonic()

        def now():
            return round((time.monotonic() - origin) * 1000, 3)

        def issue(i, j):
            at = now()
            answer = complete(j["ids"], j["count"])
            end = now()
            stats = answer["timings"]
            ok = (
                stats["cache_n"] == 0
                and stats["prompt_n"] == j["n"]
                and stats["predicted_n"] == j["count"]
                and len(answer["tokens"]) == j["count"]
                and not answer["truncated"]
            )
            match = re.search(r"(?<!\d)\d{6}(?!\d)", answer["content"])
            return dict(
                index=i,
                kind=j["kind"],
                n=j["n"],
                out=j["count"],
                at=j["at"],
                dispatch=at,
                end=end,
                latency_ms=round(end - j["at"], 3),
                slot=answer.get("id_slot"),
                prefill=stats["prompt_ms"],
                decode=stats["predicted_ms"],
                complete=bool(ok),
                correct=bool(ok and match and match[0] == j["answer"]),
                text=answer["content"],
            )

        pending = dict(enumerate(jobs))
        active = {}
        results = []
        with cf.ThreadPoolExecutor(max_workers=c["slots"]) as pool:
            while pending or active:
                if time.monotonic() > start + limit:
                    raise TimeoutError("Trace timed out")
                for f in list(active):
                    if f.done():
                        results.append(f.result())
                        del active[f]
                i = choose(pending, active.values(), now(), c)
                if i is not None:
                    j = pending.pop(i)
                    active[pool.submit(issue, i, j)] = j["kind"]
                elif active:
                    cf.wait(active, timeout=0.002, return_when=cf.FIRST_COMPLETED)
                elif pending:
                    time.sleep(0.001)
        results.sort(key=lambda s: s["index"])
    return dict(
        config=c,
        split=split,
        valid=all(r["correct"] for r in results),
        samples=results,
        setup_s=round(origin - start, 3),
        start_sensor=before,
        wall_ms=round(statistics.mean(r["latency_ms"] for r in results), 3),
        span_ms=max(r["end"] for r in results),
        peak=max(sum(s["dispatch"] <= r["dispatch"] < s["end"] for s in results) for r in results),
    )


def public(t):
    return {
        **t,
        "samples": [{k: v for k, v in s.items() if k != "text"} for s in t.get("samples", [])],
    }


GUARD = {"grace_ms": 1800, "priority": "drain"}
if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        fixtures()
        for i, (split, c) in enumerate(
            [
                ("burst", {}),
                ("generate", {}),
                ("docs", {}),
                ("dev", GUARD),
                ("dev", {"continuous": False, "slots": 4}),
            ]
        ):
            r = evaluate(c, split, STATE / f"check{i}.log")
            save(STATE / f"check{i}.json", r)
            print(i, split, r["valid"], r["wall_ms"], r["peak"], flush=True)
    if sys.argv[1] == "calibrate":
        for block in range(3):
            order = [("cal_burst", {}), ("cal_docs", GUARD), ("cal_burst", GUARD), ("cal_docs", {})]
            for split, c in order[:: -1 if block % 2 else 1]:
                p = STATE / f"{split}-{block}-{int(bool(c))}"
                if p.with_suffix(".json").exists():
                    continue
                r = evaluate(c, split, p.with_suffix(".log"))
                save(p.with_suffix(".json"), r)
                print(p.name, r["valid"], r["wall_ms"], r["peak"], flush=True)
