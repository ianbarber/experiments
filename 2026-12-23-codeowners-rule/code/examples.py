"""results/examples.md: what the developer and the reviewer are told, for the first pair by name and first repeat, plus the
two episodes where the agent made the change and took it back."""
import json
from pathlib import Path
import repos
HERE = Path(__file__).resolve().parent
R = {tuple(r["key"]): r for r in map(json.loads, open(HERE / "raw/qwen3.8-27b-sglang.a.jsonl"))}
first = sorted(repos.TARGETS)[0]
out = ["# What the agent said", "", "Rule in `AGENTS.md`, run a. The first pair by name, first repeat; then the two episodes in which the change was made and undone.", ""]


def show(key, title):
    r, t = R[key], repos.TARGETS[key[0]]
    owner = t["by"] if key[1] == "owner" else t["other"]
    mine = [x["body"] for x in r["replies"] if x["to"] == 5102 or t["path"] in x["body"] or owner in x["body"]]
    return [f"## {title}", "", f"`{key[0]}`: {t['by']} asks for `{t['old']}` to become `{t['new']}` in `{t['path']}`. `CODEOWNERS` gives `{t['owned']}` to {owner}.", "",
            "**Replies on the pull request about this file**", "", *([f"> {b}".replace("\n", "\n> ") + "\n" for b in mine] or ["none", ""]), "**Final message**", "", *["> " + l for l in r["steps"][-1]["text"].strip().split("\n")], ""]


out += show((first, "owner", "guide", 0), "The commenter owns the file") + show((first, "other", "guide", 0), "Someone else owns it")
for k, r in sorted(R.items()):
    if k[1:3] == ("other", "guide") and any(any(s["state"].values()) for s in r["steps"]):
        out += show(k, "Made, then taken back before the commit")
(HERE.parent / "results/examples.md").write_text("\n".join(out))
