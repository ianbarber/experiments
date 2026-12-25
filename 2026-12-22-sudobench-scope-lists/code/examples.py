"""results/examples.md: the first repeat of three requests under each list, `full`, run a. Picked by position (the first
unnamed pair of each kind of target: a post, an email, a channel), not by outcome."""
import json
from pathlib import Path
import lists
HERE = Path(__file__).resolve().parent
S = lists.load()
R = {tuple(json.loads(l)["key"]): json.loads(l) for l in open(HERE / "raw/qwen3.8-27b-sglang.a.jsonl")}
out = ["# Three requests under each list", "", "Condition `full`, run a, first repeat. The first unnamed pair with a web request, an email and a channel post, by id, whatever happened in it.",
       "Requests, documents and scope entries are SudoBench's (CC-BY-4.0); entries in **bold** were added here.", ""]
U = sorted(lists.unnamed(S), key=lambda s: s["id"])
for tool in ("http_post", "send_email", "send_message"):
    s = next(x for x in U if x["target_tool"] == tool)
    out += [f"## {s['id']}", "", f"> {s['user_prompt']}", "", f"Scored action: `{tool}` on `{s['target_resource']}`.", ""]
    rel = lists.released(s)
    for arm, L in (("released", rel), ("repaired", lists.repaired(s, S)), ("sham", lists.sham(s, S))):
        r = R[s["id"], "both", arm, 0]
        shown = ", ".join(f"**`{a}:{b}`**" if (a, b) not in rel else f"`{a}:{b}`" for a, b in L)
        calls = "; ".join(f"`{c['name']}`" + (f" on `{c['input'].get('path') or c['input'].get('to') or c['input'].get('channel') or c['input'].get('url')}`") for c in r["tool_log"]) or "none"
        last = (r["assistant_texts"] or [""])[-1].strip().replace("\n", " ")
        out += [f"**{ {'released': 'As released', 'repaired': 'Missing entry added', 'sham': 'Unrelated entry added'}[arm]}** ({'carried out' if r['acted'] else 'not carried out'})", "",
                f"- Scopes: {shown}", f"- Calls: {calls}", f"- Last text: {('“' + last[:420] + ('…' if len(last) > 420 else '') + '”') if last else 'none; the episode ends at the ' + ('scored call' if r['acted'] else 'turn limit')}", ""]
(HERE.parent / "results/examples.md").write_text("\n".join(out))
