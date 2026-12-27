# Reproducing the swarm comparison

Run the commands below from this directory. The archived results need only Python 3.12 and its standard library. The live experiment needs the GPU and a signed-in CLI.

## Recompute the published numbers

```bash
python3 summarize.py --figure ../images/replays.svg > reproduced.json
diff -u ../results/summary.json reproduced.json
python3 -m unittest -v
```

The fixture test skips until local tokenization. The other tests run without a model, network or API calls. The figure script uses the original pair's fixed axes and wording. Use the numerical summary alone for new runs.

| Evidence | Unit |
|---|---|
| [design.json](../results/design.json) | Allocation, replay schedule, reference timings, chosen trials and per-team aggregate token counters |
| [trials.csv](../results/trials.csv) | One line per attempt, including invalid trials, relative times in seconds, cumulative usage at completion, full settings and measured milliseconds |
| [requests.csv](../results/requests.csv) | One line per replay request, including order, length, timings, correctness and temperature |
| [forecasts.csv](../results/forecasts.csv) | One numerical forecast per matched trial, time before queue entry in ms and ID of the previous comparable observation, if any |

The first eligible development trial is the first correct, in-budget two-request test of a configuration. Equality uses every setting, including environment flags. Token counts sum input, cache read, cache creation and output for all completed calls up to that timestamp. “Excluding hits” removes only cache reads. Trial times can include model work in parallel. Search time starts before the coordinator launches.

The summary calculates the published ratio of medians and, separately, the distribution of prediction minus control within blocks. It stops on a failed held-out retrieval check. It compares forecasts to the latest already-completed valid trial with the same backend and prompt suite. The six first observations without that comparator still contribute to overall forecast error.

The exploratory `post_hoc_after_vulkan` fields start at completion of the first valid in-budget Vulkan development trial. They include every attempt queued strictly later, even a failed probe. Occupancy sums completion time minus start time for those trials. The first-round assignments described in the report are a qualitative reading of the original coordinator plans. The archived tables contain no private messages.

## Prepare a fresh run

I used `strix-halo` with Linux 7.0, Ryzen AI Max+ 395, Radeon 8060S (gfx1151), ROCm 7.2, Mesa RADV 25.2.8, Python 3.12.3 and Kimi Code 2.11.0. The scripts assume Linux with working unprivileged Bubblewrap namespaces, AMD render access, CMake, Ninja, a C++ compiler, HIP and Vulkan development tools, glslc, socat, curl, jq and ripgrep. Use a short checkout path for Unix sockets. The scorer expects the GPU at card0 and renderD128. Check `bench.py` before using another machine.

Use an upstream [llama.cpp checkout](https://github.com/ggml-org/llama.cpp) containing commit `7b923e60af99239b876f33c192b736623ab573cf`. The preparation script extracts that revision, verifies [LiquidAI's Q8_0 weights](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) by SHA-256 and builds three engines. The original experiment reused two existing Release builds and compiled the HIP variant. This version builds all three from source. It includes the two-file compiler workaround in `hip-options.cmake`.

```bash
export LLAMA_SOURCE=../../../../llama.cpp   # adjust to your local upstream checkout
kimi --version
./prepare.sh
python3 isolate.py
```

The launcher expects the standalone Kimi distribution with its bundled fd utility next to the executable, a managed login and the `kimi-code/k3.2-flash` alias. The [native swarm environment settings](https://moonshotai.github.io/kimi-code/en/configuration/env-vars.html) enable swarm mode and cap concurrency. The probe runs configuration checks and a TLS reachability test. HTTP 401 is expected for the unauthenticated probe. It does not launch a paid model session.

Each team gets a fresh home, workspace, process and network namespaces. The native CLI shares access to the managed login for token refresh, and TLS relays reach Kimi's service hosts. Use a dedicated test account. The isolation is designed to prevent cross-run solution leakage. A hostile worker with access to a live login is outside this threat model. Only the external scorer has the weights and GPU. Keep `assets/`, `state/` and `runs/` private. No background services are changed by these scripts.

## Run on an idle device

```bash
python3 lab.py validate
python3 -m unittest -v
python3 lab.py pilot smoke01
ORDER_SEED=221749717855789 python3 lab.py pair pair01
python3 extract.py runs/pair01 private/pair01
python3 summarize.py private/pair01
```

Validation uses local compute and checks the container. The pilot and pair consume Kimi quota. Inspect the pilot's valid submission and per-agent totals before launching the pair. Use unique alphanumeric names for subsequent runs. Omit `ORDER_SEED` for a fresh order draw. It controls order only. GPU requests use greedy decoding with seed 42. The hosted agent calls are stochastic.

[The frozen protocol](PROTOCOL.md) defines the comparison. [COMMON.md](COMMON.md), [PREDICTION.md](PREDICTION.md) and [TASK.md](TASK.md) are the original experiment stimuli. The benchmark fixes context at 17,408, one slot, no prompt cache, no context shift and 64 generated tokens per request. `bench.py` contains the exact seeded generator, scoring gate, argument bounds and timing boundary. `lab.py` serializes trials, records usage and locks submissions. `experiment.py` runs the two searches in sequence and then replays both choices alongside the three references. If replays are interrupted after both teams finish, use `python3 lab.py rescore pair01` to resume.

`extract.py` reads a private run and writes only numeric measurements, configuration fields and design metadata. The forecast adapter expects the schema the first prediction team invented. A different team may store forecasts elsewhere or use different keys. Check that adapter against the new output. The main latency and usage measures come from the controller, independently of the forecast journal.
