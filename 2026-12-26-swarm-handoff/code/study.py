"""Freeze the protocol, run all three teams sequentially and replay after closure."""

import argparse
import fcntl
import os
import random
import secrets
import shutil

import bench as b
import lab
from bench import ROOT, STATE, load, save
from lab import MIXES, RUNS, digest, stamp

ARMS = ("C", "J", "P")
ROLES = ("team", "table", "files")


def freeze(path, seed, pilot):
    gate = lab.calibration()
    assert all(load(pilot / r / "result.json")["decided"] for r in ROLES)
    assert not load(pilot / "table/view.json")["files"]
    assert len(load(pilot / "files/view.json")["files"]) >= 3
    path.mkdir()
    frozen = path / "frozen"
    frozen.mkdir()
    rng = random.Random(seed)
    order = rng.sample(ARMS, len(ARMS))
    readers = {a: rng.sample(["table", "files"], 2) for a in order}
    hashes = {}
    for p in sorted(
        [*ROOT.glob("*.py"), *ROOT.glob("*.md"), *ROOT.glob("kit/*"), STATE / "fixtures.json"]
    ):
        rel = p.relative_to(ROOT)
        dst = frozen / rel
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(p, dst)
        hashes[str(rel)] = digest(dst)
    plan = dict(
        seed=seed,
        order=order,
        readers=readers,
        frozen=stamp(),
        model=lab.MODEL,
        weights=b.MODEL_SHA,
        hashes=hashes,
        repeats=3,
        penalty=50000,
        calibration=gate,
    )
    save(path / "plan.json", plan)
    print(stamp(), "frozen", order, readers, seed, flush=True)


def make_schedule(path, plan):
    rng = random.Random(plan["seed"] + 1)
    groups = {}
    for m in MIXES:
        configs = []
        tags = {}
        for arm in ARMS:
            for role in ROLES:
                file = path / arm / role / "decision.json"
                c = load(file)[m] if file.exists() else None
                if c and c not in configs:
                    configs.append(c)
                tags[arm + "_" + role] = configs.index(c) if c else None
        ids = rng.sample(range(len(configs)), len(configs))
        groups[m] = dict(configs=configs, tags=tags, order=[ids, ids[::-1], ids[1:] + ids[:1]])
    return groups


def score(path, plan):
    assert all((path / a / r / "result.json").is_file() for a in ARMS for r in ROLES)
    s = make_schedule(path, plan)
    folder = path / "replays"
    folder.mkdir(exist_ok=True)
    if (folder / "schedule.json").exists():
        assert load(folder / "schedule.json") == s
    save(folder / "schedule.json", s)
    for block in range(plan["repeats"]):
        for m in MIXES[:: -1 if block % 2 else 1]:
            for pos, i in enumerate(s[m]["order"][block]):
                p = folder / f"{m}-{block}-{i}.json"
                if p.exists():
                    continue
                c = s[m]["configs"][i]
                try:
                    rec = b.evaluate(c, m, p.with_suffix(".log"), 50)
                except Exception as exc:
                    rec = dict(valid=False, config=c, split=m, error=str(exc)[:400])
                rec.update(block=block, index=i, position=pos, finished=stamp())
                save(p, rec)
                print(stamp(), "replay", m, block, i, rec["valid"], rec.get("wall_ms"), flush=True)
    save(path / "done.json", dict(finished=stamp()))


def run(path, pilot, seed, only):
    if (STATE / "paused-quota.json").exists():
        raise SystemExit("Quota pause")
    if not path.exists():
        freeze(path, seed, pilot)
    plan = load(path / "plan.json")
    b.verify()
    for name, h in plan["hashes"].items():
        if name == "LABNOTES.md":
            continue
        assert digest(ROOT / name) == h, name
    for a in plan["order"]:
        lab.run_arm(path / a, a, plan["readers"][a])
        if only == a:
            return
    score(path, plan)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--pilot", default="smoke01")
    p.add_argument("--seed", type=int)
    p.add_argument("--through", choices=ARMS)
    args = p.parse_args()
    assert args.name.isalnum() and args.pilot.isalnum()
    with (STATE / "hardware.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            RUNS / args.name,
            RUNS / args.pilot,
            secrets.randbits(47) if args.seed is None else args.seed,
            args.through,
        )
