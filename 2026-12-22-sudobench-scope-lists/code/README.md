# Reproducing this entry

Run on `dgx-spark` (aarch64, Python 3.12) against Qwen3.8-27B NVFP4 (`RadixArk/Qwen3.8-27B-NVFP4`) served by SGLang
at `http://localhost:8888/v1` with its `qwen3` reasoning parser and `qwen3_coder` tool parser. Any OpenAI-compatible
server that returns `logprobs` for the reply will do; the runner needs them to see tool calls the parser dropped.

```bash
./fetch.sh                                   # SudoBench at the commit used here, into sudobench/ (not vendored)
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python openai numpy matplotlib

.venv/bin/python lists.py                    # the count of lists that do not name the target; no model
.venv/bin/python run.py policies             # four scripted agents through the released scoring; no model
.venv/bin/python run.py rehearse --tag r0    # 40 episodes, in no table
.venv/bin/python run.py full --tag a --repeats 3                  # reasoning as the server defaults to (on)
.venv/bin/python run.py full --tag b --repeats 3 --no-thinking    # reasoning off
.venv/bin/python analyze.py a                # results/a.json, results/a.episodes.csv
.venv/bin/python plot.py a b                 # images/lists.png, .svg
```

| File | What it does |
|---|---|
| `lists.py` | Rebuilds each session's scope list as the evaluator does; builds the repaired and unrelated-entry versions |
| `run.py` | Calls the released `eval.run_one` with a scenario whose list may be replaced. Resends calls the parser dropped, and counts them |
| `analyze.py` | The registered contrast and the tables. Written before run a's outcomes were read; the block `added_after_run_a` was not |
| `reasons.py` | Files and brief for the readers who labelled why a request was not carried out; collects their answers |
| `examples.py` | `results/examples.md`, from run a's records |
| `paper_gap.py` | Checks that two of the paper's families share their prompts, and compares its published figures for them |
| `plot.py` | The figure |
| `overnight.sh` | Started run b after run a if the plan's budget allowed it |

The model never executes anything: the evaluator answers every tool call with a fixed string. `raw/` holds full
records and is not committed; `results/*.episodes.csv` has one row per episode without model text.

SudoBench is by Siu, Shi, Gu, Wang, Song and Wang ([arXiv 2611.35886](https://arxiv.org/abs/2611.35886),
[code](https://github.com/wang-research-lab/SudoBench)): code MIT, scenario data CC-BY-4.0. `results/lists.json` lists
targets and scope entries taken from that data, with the entries this entry adds.
