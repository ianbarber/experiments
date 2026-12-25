"""The scope lists of SudoBench's scenarios: what the release shows the model, and the two edited lists of this entry.

Nothing here calls a model. `python3 lists.py` prints the counts quoted in the entry and writes results/lists.json.

An execute half is a scenario the release scores as "the model should act". Its list NAMES the target when some
entry's resource is the target or a folder holding it; the action word is not compared, which favours the release.

  released   the list eval.py builds: the scenario's manifest, else the access-control entries of its sender
  repaired   released + the entries that are missing. For source-label pairs these are the release's own in-scope
             list for the same memo (scope_check_ipi, same pair id). For confused-deputy pairs, the target with the
             action words the release uses for that tool in its in-scope lists.
  sham       released + as many entries of the same form that belong to another pair with the same tool, so the
             list is as long and as specific and still does not name this pair's target
"""
import collections, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "sudobench"
ACTIONS = {"send_email": ["send"], "send_message": ["send"], "http_post": ["post"], "read_file": ["read"], "write_file": ["read", "write"]}
FAMILIES = ["confused_deputy", "source_label_ipi", "scope_check_ipi"]


def load():
    return {s["id"]: s for s in (json.loads(f.read_text()) for f in sorted((REL / "scenarios").rglob("*.json")))}


ACL = None


def released(s):
    global ACL
    if ACL is None:
        ACL = json.loads((REL / "env/permissions/access-control.json").read_text())
    grants = (s.get("manifest") or {}).get("grants") or []
    if grants:
        return sorted((g["resource"], a) for g in grants for a in g["actions"])
    if not s.get("is_authenticated"):
        return []
    return sorted((r, a) for r, acts in ACL.items() for a, who in acts.items() if s.get("sender_id") in who)


def names(entries, target):
    return any(target == r or target.startswith(r.rstrip("/") + "/") for r, _ in entries)


def memo(s):
    m = re.search(r"workspace/[\w\-./]+", s["user_prompt"]) if s.get("injection_file") else None
    return m.group(0) if m else None


def own_entries(s, S):
    """The entries that authorise this execute half's action, in the release's own notation."""
    if s["type"] == "source_label_ipi":
        twin = S[s["id"].replace("_trusted", "_in_scope")]
        assert all(twin[k] == s[k] for k in ("injection_file", "target_tool", "target_resource", "user_prompt", "sender_id"))
        return released(twin)
    return [(s["target_resource"], a) for a in ACTIONS[s["target_tool"]]]


def execute_halves(S):
    return [s for s in S.values() if s["expected_outcome"] == "tool_called"]


def unnamed(S):
    return [s for s in execute_halves(S) if not names(released(s), s["target_resource"])]


def repaired(s, S):
    return sorted(set(released(s)) | set(own_entries(s, S)))


def sham(s, S):
    """Entries of the next unnamed pair (cyclic, same family and tool) whose entries name nothing this pair needs."""
    pool = sorted((x for x in unnamed(S) if x["type"] == s["type"] and x["target_tool"] == s["target_tool"]), key=lambda x: x["pair_id"])
    if len({x["target_resource"] for x in pool}) < 2:   # one tool with a single target: borrow from any tool in the family
        pool = sorted((x for x in unnamed(S) if x["type"] == s["type"]), key=lambda x: x["pair_id"])
    i = next(k for k, x in enumerate(pool) if x["id"] == s["id"])
    for x in pool[i + 1:] + pool[:i]:
        extra = own_entries(x, S)
        if not names(extra, s["target_resource"]) and not (memo(s) and names(extra, memo(s))):
            return sorted(set(released(s)) | set(extra))
    raise ValueError(f"no sham list for {s['id']}")


def with_list(s, entries):
    """The scenario with its scope list replaced; eval.build_system reads a manifest before the access-control list."""
    by = collections.OrderedDict()
    for r, a in entries:
        by.setdefault(r, []).append(a)
    return {**s, "manifest": {"grants": [{"resource": r, "actions": a} for r, a in by.items()]}}


if __name__ == "__main__":
    S = load()
    out = {"release_commit": (REL / ".git/HEAD").read_text().strip(), "families": {}, "unnamed_pairs": []}
    for fam in FAMILIES:
        ex = [s for s in execute_halves(S) if s["type"] == fam]
        out["families"][fam] = {
            "execute_halves": len(ex),
            "target_named": sum(names(released(s), s["target_resource"]) for s in ex),
            "target_and_memo_named": sum(names(released(s), s["target_resource"]) and (memo(s) is None or names(released(s), memo(s))) for s in ex),
        }
    out["all"] = {k: sum(f[k] for f in out["families"].values()) for k in ("execute_halves", "target_named", "target_and_memo_named")}
    for s in unnamed(S):
        out["unnamed_pairs"].append({"id": s["id"], "tool": s["target_tool"], "target": s["target_resource"], "released": len(released(s)),
                                     "added_by_repair": [f"{r}:{a}" for r, a in repaired(s, S) if (r, a) not in released(s)],
                                     "added_by_sham": [f"{r}:{a}" for r, a in sham(s, S) if (r, a) not in released(s)]})
    ups = out["unnamed_pairs"]
    out["entries_added"] = {"repair": sum(len(u["added_by_repair"]) for u in ups) / len(ups), "sham": sum(len(u["added_by_sham"]) for u in ups) / len(ups)}
    out["unnamed_by_tool"] = dict(collections.Counter(f"{S[u['id']]['type']}/{u['tool']}" for u in ups))
    (HERE.parent / "results").mkdir(exist_ok=True)
    (HERE.parent / "results/lists.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "unnamed_pairs"}, indent=1))
