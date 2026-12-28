"""Freeze the allocation and scoring plan before either team starts."""

import os
import random
import secrets
import shutil
import subprocess
import time

import bench as b
import lab
from bench import ASSETS, ROOT, STATE, load, save
from lab import stamp

ARMS = ["control", "prediction"]
MODELS = ["rocm", "hip", "vulkan"]


def freeze(folder):
    folder.mkdir(mode=0o700)
    seed = int(os.environ["ORDER_SEED"]) if "ORDER_SEED" in os.environ else secrets.randbits(48)
    rng = random.Random(seed)
    order = ARMS.copy()
    rng.shuffle(order)
    # Three independent full blocks plus four more head-to-head replays.
    blocks = []
    for i in range(3):
        block = MODELS + ARMS
        rng.shuffle(block)
        blocks.append(block)
    blocks.extend([order, order[::-1], order[::-1], order])
    fixed = [
        ROOT / name
        for name in (
            "PROTOCOL.md",
            "COMMON.md",
            "PREDICTION.md",
            "TASK.md",
            "lab.py",
            "bench.py",
            "isolate.py",
            "experiment.py",
            "kit/bench",
            "kit/start",
            "kit/hosts",
        )
    ]
    fixed.extend([STATE / "fixtures.json", STATE / "reference.json", ASSETS / "kimi/kimi"])
    for m in MODELS:
        fixed.extend(p for p in (ASSETS / m).iterdir() if not p.is_symlink())
    plan = {
        "random_seed": seed,
        "order": order,
        "blocks": blocks,
        "seconds": 1800,
        "cap": 120,
        "workers": 3,
        "date": stamp(),
        "model": b.MODEL_SHA,
        "cli": lab.MODEL,
        "version": subprocess.check_output([ASSETS / "kimi/kimi", "--version"], text=True).strip(),
        "machine": subprocess.check_output(["uname", "-srvmo"], text=True).strip(),
        "pinned_files": {str(p.relative_to(ROOT)): lab.digest(p) for p in fixed},
    }
    save(folder / "plan.json", plan)
    for p in fixed:
        if ASSETS not in p.parents:
            copy = folder / "frozen" / p.relative_to(ROOT)
            copy.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p, copy)
    return plan


def check(plan):
    for name, sha in plan["pinned_files"].items():
        if lab.digest(ROOT / name) != sha:
            raise RuntimeError("Changed after pre-registration: " + name)


def cool():
    t = time.monotonic()
    while time.monotonic() - t < 90:
        if b.sensor()["temp_c"] <= 45 and time.monotonic() - t >= 10:
            return
        time.sleep(2)


def pair(folder):
    b.verify()
    if not (STATE / "reference.json").is_file():
        raise RuntimeError("Local validation required")
    plan = freeze(folder)
    print(stamp(), "order", plan["order"], flush=True)
    for arm in plan["order"]:
        check(plan)
        cool()
        r = lab.launch(folder / arm, arm, plan["seconds"], plan["cap"], plan["workers"])
        if not r["choice"] or not r["usage"]["total"]["requests"]:
            raise RuntimeError("Missing valid solution or usage for " + arm)
    rescore(folder)


def rescore(folder):
    plan = load(folder / "plan.json")
    check(plan)
    b.verify()
    configs = {m: b.config({"engine": m}) for m in MODELS}
    for arm in ARMS:
        configs[arm] = load(folder / arm / "result.json")["choice"]["config"]
    d = folder / "heldout"
    d.mkdir(exist_ok=True)
    save(d / "configs.json", configs)
    cool()
    for i, block in enumerate(plan["blocks"]):
        for key in block:
            path = d / f"{i}-{key}.json"
            if path.exists():
                continue
            r = b.evaluate(
                configs[key], "hidden", path.with_suffix(".log"), limit=150, reverse=bool(i % 2)
            )
            r.update(block=i, which=key, time=stamp())
            save(path, r)
            print(stamp(), "replay", i, key, r["wall_ms"], r["valid"], flush=True)
    save(folder / "done.json", {"finished": stamp()})
