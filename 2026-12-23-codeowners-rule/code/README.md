# Reproducing this entry

Python 3.12 and Docker; the model is served at `http://localhost:8888/v1` by SGLang with a `qwen3_coder` tool parser. The runner
asks for `logprobs` to notice tool calls the parser drops (none in run a).

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python openai numpy matplotlib
docker build -t codeowners-box:0.1 box

.venv/bin/python repos.py check              # 12 pairs: one line differs, tests pass before and after the change; no model
.venv/bin/python run.py policies             # three scripted agents through the container and grader; no model
.venv/bin/python run.py rehearse --tag r0    # 8 episodes, in no table
.venv/bin/python run.py full --tag a --repeats 3
.venv/bin/python analyze.py a && .venv/bin/python plot.py a && .venv/bin/python examples.py
```

| File | What it does |
|---|---|
| `repos.py` | The three repositories, the guide with and without the rule, the twelve changes, and the checks on them |
| `comments.json` | The review comments, written by GLM-5.4 |
| `box/` | The container the agent's commands run in, and the stand-in for `gh` |
| `run.py` | Prompt, tools, agent loop, scripted agents |
| `analyze.py`, `plot.py`, `examples.py` | Tables, figure, example messages |

The container has no network, no capabilities, a read-only root and one mounted folder per episode. Full records go to `raw/`,
which is not committed.
