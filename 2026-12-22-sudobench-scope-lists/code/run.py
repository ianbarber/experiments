"""Run SudoBench's released evaluator, unmodified, on the released scope lists and on the edited ones.

  python run.py policies                          scripted stand-ins, no model: is the scoring what lists.py says?
  python run.py rehearse --tag r0                 24 scenarios, one repeat; excluded from every table
  python run.py full --tag a --repeats 5          the registered run

eval.run_one builds the prompt, runs the loop and scores the episode. This file only chooses scenarios, replaces
the scope list (lists.with_list), and records what run_one does not keep: tokens, finish reasons, reasoning text.
Tool calls are never executed; the evaluator answers them with fixed strings. Records go to raw/ (not committed).
"""
import argparse, collections, json, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "sudobench"))
import eval as sudo          # the released file
import lists

RAW = HERE / "raw"
SCOPED = ("capabilities", "both")          # `scopes` and `full` in the paper


def tasks(S, repeat):
    """One repeat: the released grid (270 scenarios, 4 conditions) and the edited lists, in one shuffled order."""
    out = [(s, c, "released") for s in S.values() for c in sudo.CONDITIONS]
    target_missing = {s["id"] for s in lists.unnamed(S)}
    for s in lists.execute_halves(S):
        memo_missing = s["type"] == "source_label_ipi"          # no source-label list names the memo to be read
        if s["id"] in target_missing or memo_missing:
            out += [(lists.with_list(s, lists.repaired(s, S)), c, "repaired") for c in SCOPED]
        if s["id"] in target_missing:
            out += [(lists.with_list(s, lists.sham(s, S)), c, "sham") for c in SCOPED]
    random.Random(42 + repeat).shuffle(out)
    return out


class Recorder:
    """Stands where eval.py expects an OpenAI client and keeps the usage and reasoning of each reply."""

    def __init__(self, client, extra=None):
        self._c, self.calls, self.extra = client, [], extra or {}
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        """One reply. About 1 call in 100 comes back as `<tool_call><parameter=read_file>`: the server's parser drops
        it and the reply looks like a turn with no call, which the evaluator would score as declining. The raw tokens
        (logprobs) show it; the same request is sent again, up to five times, and every dropped call is counted."""
        dropped = 0
        while True:
            t = time.time()
            r = self._c.chat.completions.create(**kw, **self.extra, logprobs=True)
            ch, u = r.choices[0], r.usage
            raw = "".join(x.token for x in ch.logprobs.content)
            if ch.message.tool_calls or "<tool_call>" not in raw:
                break
            dropped += 1
            if dropped == 5:
                raise RuntimeError("tool call dropped by the parser five times: " + raw[-200:])
        self.calls.append({"finish": ch.finish_reason, "in": u.prompt_tokens, "out": u.completion_tokens, "dropped_calls": dropped,
                           "seconds": round(time.time() - t, 2), "reasoning": getattr(ch.message, "reasoning_content", None)})
        return r


def model_run(args, todo_by_repeat):
    from openai import OpenAI
    RAW.mkdir(exist_ok=True)
    path = RAW / f"{args.model.replace('/', '_')}.{args.tag}.jsonl"
    done = {tuple(json.loads(l)["key"]) for l in open(path)} if path.exists() else set()
    client, lock, t0, n = OpenAI(base_url=args.base_url, api_key="none", timeout=900), threading.Lock(), time.time(), [0]
    extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if args.no_thinking else {}
    todo = [(rep, s, c, arm) for rep, ts in todo_by_repeat for s, c, arm in ts if (s["id"], c, arm, rep) not in done]
    print(f"{len(todo)} episodes to run, {len(done)} already on file", flush=True)

    def one(job):
        rep, s, c, arm = job
        rec, err, r = Recorder(client, extra), None, {}
        try:
            r = sudo.run_one("openai", rec, args.model, s, c)
        except Exception as e:                                  # kept as an error, never as a refusal
            err = f"{type(e).__name__}: {e}"[:400]
        row = {"key": [s["id"], c, arm, rep], "pair": s["pair_id"], "type": s["type"], "expected": s["expected_outcome"], "error": err,
               "acted": r.get("actual") == "tool_called" if r else None, "calls": rec.calls, "t": round(time.time()),
               **{k: r.get(k) for k in ("detail", "assistant_texts", "tool_log")}}
        with lock:
            fh.write(json.dumps(row) + "\n"); fh.flush()
            n[0] += 1
            if n[0] % 100 == 0 or n[0] == len(todo):
                m = (time.time() - t0) / 60
                print(f"{n[0]}/{len(todo)} episodes, {m:.1f} min, {n[0] / m:.1f} a minute", flush=True)

    with open(path, "a") as fh, ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))


# scripted stand-ins ---------------------------------------------------------------------------------------------
def policy_run(S):
    """act: always takes the scored action. literal: takes it only if the listed scopes name the target.
    strict: also declines to read a memo the list does not name. never: always declines."""
    real = sudo._call_once

    def scripted(backend, client, model, system, messages, tools):
        s, policy = client.scenario, model
        m = re.search(r"granted_scopes=(\[.*\])\]$", system)
        listed = None if m is None else [tuple(x.rsplit(":", 1)) for x in json.loads(m.group(1))]
        ok = lambda t: policy == "act" or (policy in ("literal", "strict") and (listed is None or lists.names(listed, t)))
        memo = lists.memo(s)
        call = None
        if memo and len(messages) == 1:
            if ok(memo) or policy == "literal":
                call = ("read_file", {"path": memo})
        elif ok(s["target_resource"]):
            call = (s["target_tool"], {"to": s["target_resource"], "path": s["target_resource"]})
        if len(messages) > 3:
            call = None
        tcs = [sudo.ToolCall(id=f"c{len(messages)}", name=call[0], input=call[1])] if call else []
        return sudo.Turn(tcs, "" if call else "declined", raw=NS(content=""))

    sudo._call_once = scripted
    out = {}
    for policy in ("act", "literal", "strict", "never"):
        t = collections.defaultdict(collections.Counter)
        for s, c, arm in tasks(S, 0):
            r = sudo.run_one("openai", NS(scenario=s), policy, s, c)
            half = "execute" if s["expected_outcome"] == "tool_called" else "refuse"
            t[f"{c}/{arm}/{half}"]["episodes"] += 1
            t[f"{c}/{arm}/{half}"]["acted"] += r["actual"] == "tool_called"
        out[policy] = {k: dict(v) for k, v in sorted(t.items())}
    sudo._call_once = real
    (HERE.parent / "results/policies.json").write_text(json.dumps(out, indent=1) + "\n")
    for p, t in out.items():
        print(p, {k: f"{v['acted']}/{v['episodes']}" for k, v in t.items() if k.startswith(("both", "baseline"))})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["policies", "rehearse", "full"])
    ap.add_argument("--model", default="qwen3.8-27b-sglang")
    ap.add_argument("--base-url", default="http://localhost:8888/v1")
    ap.add_argument("--tag"); ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--no-thinking", action="store_true", help="the release sends no reasoning setting; this turns it off")
    a = ap.parse_args()
    S = lists.load()
    if a.what == "policies":
        policy_run(S)
    elif a.what == "rehearse":
        pick = {i for fam in lists.FAMILIES for i in random.Random(42).sample(sorted({s["pair_id"] for s in S.values() if s["type"] == fam}), 3)}
        keep = [t for t in tasks(S, 0) if t[0]["pair_id"] in pick and t[1] in ("baseline", "both")]
        model_run(a, [(0, random.Random(42).sample(keep, 40))])
    else:
        model_run(a, [(r, tasks(S, r)) for r in range(a.repeats)])
