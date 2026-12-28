# Can a shared forecast help the next agent use a swarm’s discoveries?

**Date:** 2026-12-26 · **Machine:** `strix-halo` (Ryzen AI Max+ 395, Radeon 8060S, 128 GB unified memory)

## Brief

Three Kimi K3.2 Flash swarms tuned concurrent LFM3-1.7B serving. I gave two new agents each swarm’s trial table. One also got its files. Did a shared performance model help the next agent choose a faster policy?

## Headline results

- **The journal pair saw the largest gain.** With files, latency fell 5.30% for the journal pair, 1.98% for journal plus forecasts and 1.09% for free coordination. The primary comparison was −3.31 percentage points for forecasts versus journal.
- **One decision accounted for most of the gap.** On document-heavy traffic the journal reader with files chose one slot, saving 8.86% over the two slots chosen by the other reader. Both forecast readers already chose one slot.
- **The forecasting swarm ran 30 trials against 61 for the journal team.** It consumed 507,652 agent tokens excluding cache reads against 313,534. Their elapsed times were within ten seconds.
- **Readers with files finished sooner in all three pairs.** This exploratory result covers six fresh sessions. The study had one swarm per condition.

![The journal pair gained 5.3% on average, compared with 2.0% for journal plus forecasts and 1.1% for free coordination](images/handoff.svg)

Each row represents one swarm and two readers. The diamond averages the gains on both workloads. The square shows the document-heavy result that drove the gap.

## Contents

| File | Contents |
|---|---|
| [Report](REPORT.md) | The trial and token trade-off across both experiments, then the handoff test |
| [Lab notebook](LABNOTES.md) | Initial sketches, calibration, pilot, observations and verdict |
| [Protocol](code/PROTOCOL.md) | Pre-run hypothesis, score and stopping rules |
| [Code and instructions](code/README.md) | Reproduce the analysis, interactive viewer, figure and live experiment |
| [Measurements](results/) | Trial and request tables, decisions, replay schedule and summary |
