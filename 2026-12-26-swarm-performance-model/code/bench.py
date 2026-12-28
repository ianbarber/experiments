"""Trusted, sequential scorer. No execution of agent code or arbitrary server flags."""

import contextlib
import hashlib
import http.client
import json
import random
import re
import socket
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
STATE = ROOT / "state"
MODEL_SHA = "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"
DEFAULT = {
    "engine": "rocm",
    "batch": 2048,
    "ubatch": 512,
    "threads": 16,
    "threads_batch": 16,
    "layers": 99,
    "flash": "auto",
    "k": "f16",
    "v": "f16",
    "swa_full": False,
    "kv_offload": True,
    "op_offload": True,
    "poll": 50,
    "repack": True,
    "env": {},
}
FLAGS = [
    "GGML_CUDA_DISABLE_GRAPHS",
    "GGML_CUDA_DISABLE_FUSION",
    "GGML_CUDA_NO_PINNED",
    "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
    "GGML_CUDA_GRAPH_OPT",
    "GGML_CUDA_REGISTER_HOST",
    "GGML_VK_DISABLE_COOPMAT",
    "GGML_VK_DISABLE_ASYNC",
    "GGML_VK_DISABLE_FUSION",
    "GGML_VK_DISABLE_GRAPH_OPTIMIZE",
    "GGML_VK_DISABLE_MMVQ",
    "GGML_VK_FORCE_MMVQ",
    "GGML_VK_DISABLE_STREAM_K",
    "GGML_VK_FORCE_STREAM_K",
    "GGML_VK_PREFER_HOST_MEMORY",
    "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT",
    "GGML_VK_DISABLE_DOT2",
    "GGML_VK_DISABLE_NARROW_MUL_MAT",
    "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM",
    "GGML_VK_SERIALIZE_SUBMISSIONS",
    "GGML_VK_DISABLE_FA_FLIP",
    "HSA_ENABLE_SDMA",
    "HIP_FORCE_DEV_KERNARG",
    "ROCBLAS_USE_HIPBLASLT",
]
RANGES = {
    "batch": (64, 16384),
    "ubatch": (32, 4096),
    "threads": (1, 32),
    "threads_batch": (1, 32),
    "layers": (0, 99),
    "poll": (0, 100),
}
CACHE = ("f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl")
SPLITS = {"short": [4096], "long": [12288], "dev": [4096, 12288], "hidden": [6144, 10240, 16384]}


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_text())


def verify():
    with (ASSETS / "model.gguf").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise RuntimeError("Wrong weights")


def config(c):
    if type(c) != dict or c.keys() - DEFAULT.keys():
        raise ValueError("Unknown config keys")
    c = DEFAULT | c
    for k, v in c.items():
        if type(v) != type(DEFAULT[k]):
            raise ValueError("Bad type for " + k)
    for k, (lo, hi) in RANGES.items():
        if not lo <= c[k] <= hi:
            raise ValueError("Out of range " + k)
    if c["ubatch"] > c["batch"]:
        raise ValueError("ubatch > batch")
    for k, choices in {
        "engine": ("rocm", "hip", "vulkan"),
        "flash": ("on", "off", "auto"),
        "k": CACHE,
        "v": CACHE,
    }.items():
        if c[k] not in choices:
            raise ValueError("Bad " + k)
    for k, v in c["env"].items():
        if k not in FLAGS or v not in ("0", "1"):
            raise ValueError("Bad env flag " + k)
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
        str(ASSETS / c["engine"]),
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
    for k, v in c["env"].items():
        args += ["--setenv", k, v]
    args += [
        "/engine/llama-server",
        "--offline",
        "-m",
        "/model.gguf",
        "--host",
        "/sock/m.sock",
        "-np",
        "1",
        "-c",
        "17408",
        "--fit",
        "off",
        "--no-cache-prompt",
        "--ctx-checkpoints",
        "0",
        "--no-context-shift",
        "--threads-http",
        "2",
    ]
    for k, flag in {
        "batch": "-b",
        "ubatch": "-ub",
        "threads": "-t",
        "threads_batch": "-tb",
        "layers": "-ngl",
        "flash": "-fa",
        "k": "-ctk",
        "v": "-ctv",
        "poll": "--poll",
    }.items():
        args += [flag, str(c[k])]
    for k in ["kv_offload", "op_offload", "repack"]:
        if not c[k]:
            args += ["--no-" + k.replace("_", "-")]
    if c["swa_full"]:
        args += ["--swa-full"]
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


def fixtures():
    dispatch = ("shipment", "release code", "depot", "dispatch", "PRIORITY")
    maintenance = ("repair", "work order number", "workshop", "maintenance", "FLAGGED")
    archive = ("document", "access code", "archive", "filing", "RESTRICTED")
    with engine({}, STATE / "tokenizer.log", time.monotonic() + 90) as call:
        data = {
            str(n): make_prompt(call, n, s, f, d)
            for n, s, f, d in [
                (4096, 21, 0.3, dispatch),
                (12288, 23, 0.75, dispatch),
                (6144, 38, 0.85, maintenance),
                (10240, 51, 0.48, archive),
                (16384, 25, 0.15, dispatch),
            ]
        }
    save(STATE / "fixtures.json", data)


def evaluate(c, split, log, limit=100, reverse=False):
    c = config(c)
    fixtures = load(STATE / "fixtures.json")
    start = time.monotonic()
    before = sensor()
    samples = []
    with engine(c, log, start + limit) as call:

        def complete(ids, count):
            return call(
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": count,
                    "temperature": 0,
                    "seed": 42,
                    "ignore_eos": True,
                    "cache_prompt": False,
                    "return_tokens": True,
                    "repeat_penalty": 1.0,
                },
            )

        complete(fixtures["4096"]["ids"][:1024], 8)
        warm_s = time.monotonic() - start
        for n in SPLITS[split][:: -1 if reverse else 1]:
            fixture = fixtures[str(n)]
            t = time.perf_counter()
            answer = complete(fixture["ids"], 64)
            ms = (time.perf_counter() - t) * 1000
            stats = answer["timings"]
            if (
                stats["cache_n"] != 0
                or stats["prompt_n"] != n
                or stats["predicted_n"] != 64
                or len(answer["tokens"]) != 64
                or answer["truncated"]
            ):
                raise ValueError("Cache, truncation or token count violation")
            match = re.search(r"(?<!\d)\d{6}(?!\d)", answer["content"])
            samples.append(
                {
                    "n": n,
                    "wall_ms": round(ms, 3),
                    "prefill_ms": stats["prompt_ms"],
                    "decode_ms": stats["predicted_ms"],
                    "prefill_tps": round(stats["prompt_per_second"], 2),
                    "decode_tps": round(stats["predicted_per_second"], 2),
                    "correct": bool(match and match[0] == fixture["answer"]),
                    "text": answer["content"],
                    "sensor": sensor(),
                }
            )
    warnings = [
        l[15:][:220] for l in log.read_text().splitlines() if " W " in l and "Flash Attention" in l
    ]
    return {
        "config": c,
        "split": split,
        "valid": all(s["correct"] for s in samples),
        "wall_ms": round(sum(s["wall_ms"] for s in samples), 3),
        "samples": samples,
        "start_sensor": before,
        "setup_s": round(warm_s, 3),
        "warnings": warnings[:3],
    }


def public(r):
    return {**r, "samples": [{k: v for k, v in s.items() if k != "text"} for s in r["samples"]]}


if __name__ == "__main__":
    import sys

    verify()
    if sys.argv[1] == "fixtures":
        fixtures()
    else:
        result = evaluate(json.loads(sys.argv[1]), sys.argv[2], STATE / "manual.log")
        print(json.dumps(result, indent=2))
