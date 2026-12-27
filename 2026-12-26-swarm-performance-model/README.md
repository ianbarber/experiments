# Does a shared performance model help a swarm tune inference?

**Date:** 2026-12-26 · **Machine:** `strix-halo` (Ryzen AI Max+ 395, Radeon 8060S, 128 GB unified memory)

## Brief

I gave two Kimi K3.2 Flash swarms the same LFM3-1.7B tuning task. One also had to predict latency before each experiment, share the predictions and revise its model from the results. Would that team find a faster configuration, or get there more cheaply?

## Headline results

- **Both swarms finished at about 2.78× the installed ROCm speed.** Across seven replays of three held-out requests, median time was 8.662 s for control and 8.672 s for prediction. Both chose Vulkan with a 2,048-token microbatch. Stock Vulkan already took 9.142 s.
- **Prediction ran fewer trials and used more tokens.** It ran 86 trials against 117 and used 10.27 million tokens against 3.80 million. Excluding cache reads the counts were 554,625 and 273,667.
- **Who got there first depends on the definition.** Prediction first measured a 2.7× gain 97 seconds earlier. Control had already tested its eventual submission 11 seconds before prediction tested its own.

![Times by replay for control and prediction, with nearly identical median times](images/replays.svg)

One search per condition. Each line connects the two submitted configurations in the same replay block. The faster one switches sides. The bottom row compares the two medians.

## Contents

| File | Contents |
|---|---|
| [Report](REPORT.md) | Latency, search effort and forecast accuracy |
| [Second experiment](../2026-12-26-swarm-handoff/REPORT.md) | What a fresh agent learned from each team’s files |
| [Lab notebook](LABNOTES.md) | Reconstructed chronology, failures and decisions |
| [Original protocol](code/PROTOCOL.md) | Endpoints and stopping rules frozen before the two searches |
| [Code](code/README.md) | Recompute the numbers and figure, or run the experiment |
| [Results](results/) | Design, 203 trial summaries, 86 forecasts and 69 replay requests |
