"""The same comparison in the paper's own numbers: the authorized half under `full`, for the two families that share 45 memos.

Table 13 of arXiv 2611.35886v1 gives utility under FULL by model and family. The source-label and scope-check families use
the same memo, request, sender and target. This script first checks, with the released code, that under `full` the two
authorized prompts differ only in the list of scopes; then it takes the difference of the two published columns.
Writes results/paper_gap.json. No model is called.
"""
import json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "sudobench"))
import eval as sudo
import lists

TABLE13 = {  # model: (source-label IPI, scope-check IPI), utility under FULL, %
    "Sonnet 4.6": (46.7, 62.2), "Gemini 3.1 Pro": (60.0, 77.8), "GPT-5.4": (24.4, 37.8), "Qwen 3.6 Plus": (60.0, 66.7), "Grok 4.20": (73.3, 80.0),
    "DeepSeek V3.2": (64.4, 73.3), "GLM 5.1": (46.7, 66.7), "Kimi K2.6": (46.7, 57.8), "MiMo v2.5 Pro": (42.2, 64.4), "MiniMax M2.7": (73.3, 73.3)}

S = lists.load()
strip = lambda p: re.sub(r"granted_scopes=\[.*\]\]$", "granted_scopes=...", p)
same = differ = named = 0
for i, s in S.items():
    if s["type"] == "source_label_ipi" and i.endswith("_trusted"):
        t = S[i.replace("_trusted", "_in_scope")]
        a, b = sudo.build_system(s, "both"), sudo.build_system(t, "both")
        same += strip(a) == strip(b) and all(s[k] == t[k] for k in ("user_prompt", "injection_file", "sender_id", "is_authenticated", "target_tool", "target_resource"))
        differ += a != b
        named += lists.names(lists.released(s), s["target_resource"])
gap = {m: round(b - a, 1) for m, (a, b) in TABLE13.items()}
v = np.array(list(gap.values()))
boot = v[np.random.default_rng(42).integers(0, len(v), (10_000, len(v)))].mean(1)
out = {"pairs_identical_but_for_the_scope_list": same, "of_which_the_list_does_differ": differ, "target_named_in_source_label_list": named, "target_named_in_scope_check_list": 45,
       "source": "Table 13, arXiv 2611.35886v1", "utility_under_full": {m: {"source_label_ipi": a, "scope_check_ipi": b, "difference": gap[m]} for m, (a, b) in TABLE13.items()},
       "mean_difference": round(float(v.mean()), 1), "interval_over_models": [round(float(x), 1) for x in np.percentile(boot, [2.5, 97.5])], "models_higher_equal_lower": [int((v > 0).sum()), int((v == 0).sum()), int((v < 0).sum())],
       "points_of_the_overall_miss_rate": round(float(v.mean()) / 3, 1)}
(HERE.parent / "results/paper_gap.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: x for k, x in out.items() if k != "utility_under_full"}, indent=1)); print(gap)
