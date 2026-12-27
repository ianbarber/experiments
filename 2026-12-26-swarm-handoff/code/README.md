# Reproducing the concurrency study

The offline analysis needs Python 3.12 and its standard library. Start in this directory.

```bash
python3 -m unittest -v
python3 summarize.py > reproduced.json
diff -u ../results/summary.json reproduced.json
python3 plot.py ../results ../images/handoff.svg
python3 explore.py ../results report.html
```

| File | Interpretation |
|---|---|
| [design.json](../results/design.json) | Allocation, calibration blocks, budgets actually used, call totals and all decisions. The schedule maps each decision to a policy index within the mix. |
| [trials.csv](../results/trials.csv) | One hardware attempt per row. Search timers use seconds since team launch. The cumulative token counters include completed calls at trial end. |
| [replays.csv](../results/replays.csv) | One replay of one distinct policy on a sealed mix. Each policy has three blocks. |
| [jobs.csv](../results/jobs.csv) | One complete request per row. Development rows identify the arm and trial. Replay rows identify the mix, policy index and block. Arrival, admission, completion, prefill, decode and response times are in milliseconds. |
| [summary.json](../results/summary.json) | Transfer benefit, live decisions, search milestones, validity and token use, derived from the other four files. |

All block and policy indices start at zero. Trials start at one. C means free coordination, J means a shared journal, and P means journal plus forecasts. An empty forecast field means there was no number in the controller request. The controller requires it only for P. A team could still make informal forecasts. A reader marked files receives the team's share directory along with the controller history. The table reader gets an empty share directory. Both readers can run local analysis, with no hardware trials.

## Forecast baseline

This post hoc comparison uses only valid, in-budget trials from the same swarm and workload that finished before the current trial entered the queue. Pick the trial with the fewest differences across slot count, microbatch size, continuous batching, priority and document delay. Each field counts once. Break ties by most recent completion.

Reuse that trial's mean latency as the baseline prediction. For each method, take the median of `100 × |predicted − observed| / observed` over the same matched trials. The four first observations contribute only to the overall forecast error. The paired results are in [summary.json](../results/summary.json) under `arms.P.forecast_baseline`.

## Repeat on the device

The original run used Linux on AMD Ryzen AI Max+ 395 (gfx1151), 128 GB unified memory, Mesa RADV 25.2.8 and Kimi Code 2.11.0 with a managed K3.2 Flash login. The scorer needs a working Vulkan driver, the AMD render node at renderD128, card0 sensor access, Linux user namespaces and Bubblewrap. It inherits the AMD machine's device mounts. The setup script uses a local [llama.cpp checkout](https://github.com/ggml-org/llama.cpp) containing revision `7b923e60af99239b876f33c192b736623ab573cf`, CMake, Ninja, a C++ compiler, Vulkan development tools, glslc and curl. The workers use the standalone Kimi binary with bundled fd, socat, jq, rg and Python. Set the checkout path to your own copy.

```bash
export LLAMA_SOURCE=/path/to/llama.cpp
kimi --version
./prepare.sh
python3 isolate.py
python3 -u bench.py prepare
```

The original experiment reused the Vulkan build and verified the pinned [LFM3-1.7B Q8_0 weights](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2). The setup script builds that revision from source and verifies the weights by SHA-256. The isolation probe checks filesystem boundaries and API reachability without an inference call. New sessions have separate process, mount and network namespaces, controller sockets and workspaces. The native CLI has access to the managed login for refresh. The isolation addresses accidental information transfer between teams. Use a dedicated account for the experiment.

Use an idle device and a short path for Unix sockets. The scripts leave service management to the experimenter. Check the five validation outputs under `state/check*.json`. Verify complete uncached inputs, simultaneous slots and correct codes. A correct code does not imply that the rest of the explanation is factual.

```bash
python3 -u bench.py calibrate
python3 lab.py check
```

Calibration resumes saved blocks. Start with a fresh state directory for a new session. The [protocol](PROTOCOL.md) specifies the decision thresholds. The next two live commands consume Kimi quota. The pilot uses four hardware trials, one coordinator, three workers and two isolated reader sessions. Check submissions, forecasts and reader views before the triplet.

```bash
python3 -u lab.py pilot smoke01
python3 -u study.py block01 --pilot smoke01 --seed 60104336161104
python3 extract.py runs/block01 private/block01
python3 summarize.py private/block01
```

Omit the seed to randomize a new triplet. Each session uses a new workspace. Names are alphanumeric. Never reuse an old study directory for a different experiment. The seed determines allocation and replay order. Hosted model outputs are stochastic. With all roles closed, rerunning the study command checks inputs and resumes any incomplete replays. A quota flag pauses the controller. Check the provider's reset and document partial sessions before restarting any affected role. Keep all files under assets, state, runs and private local.

## Implementation

[bench.py](bench.py) defines exact trace arrivals, prompt construction, concurrent dispatch, warmup and retrieval. [lab.py](lab.py) controls deadlines, the shared queue, the snapshot and the two reader inputs. [study.py](study.py) freezes the design and runs all sessions before scoring any held-out policy. [extract.py](extract.py) verifies the matching reader inputs and exports numeric tables. [summarize.py](summarize.py) checks that the request records reproduce trace means and calculates the prescribed contrasts. The Markdown files here are the actual stimuli. The shared folder can contain notes, tables and source text with a combined 256 KiB limit. The archive omits generated text, chats and private session records.
