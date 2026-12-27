# Can agent swarms trade tokens for hardware trials?

**In two experiments, the swarm asked to forecast performance ran 31 fewer hardware trials each time.** On concurrent serving it used half the device time and 62% more agent tokens than the swarm keeping a journal. Both took about 15 minutes.

| Task | Coordination | Trials | Device time | Swarm time | Agent tokens |
|---|---|---:|---:|---:|---:|
| Single requests | Free | 117 | 992 s | 20m 11s | 273,667 |
| Single requests | Forecasts | 86 | 741 s | 19m 23s | 554,625 |
| Concurrent requests | Free | 61 | 583 s | 16m 42s | 268,766 |
| Concurrent requests | Journal | 61 | 559 s | 14m 42s | 313,534 |
| Concurrent requests | Journal + forecasts | 30 | 271 s | 14m 52s | 507,652 |

Device time includes trial setup. Swarm time includes the final decision. Tokens exclude cache reads and the separate reader sessions.

## What did the workers share?

I gave each Kimi K3.2 Flash swarm one coordinator, three workers and exclusive access to a Strix Halo running LFM3-1.7B Q8_0. In the [first experiment](../2026-12-26-swarm-performance-model/REPORT.md), both teams found Vulkan on trial two. Their final configurations finished 10 ms apart on an 8.7 s workload. The teams divided the work differently and both kept notes.

For concurrent serving I fixed the backend at Vulkan and gave each worker three opening trials on one specialty. One tested long documents, one concurrent generation and one bursts of short requests. They then shared a queue for up to 22 minutes or 72 trials in total.

The first team coordinated freely. The journal team recorded each test's purpose, outcome, lesson and next decision. The third team kept the same journal and also predicted latency before each test, checked the error and revised a shared model.

On 26 trials, median absolute percentage error was **5.0% for the forecasts versus 5.2% for reusing the closest earlier measurement** on the [same workload](code/README.md#forecast-baseline). The first trial of each workload had no match. Including those four trials raised forecast error to 6.77% overall.

The journal team first cut development latency by 10% at 3m 03s, the forecasting team at 5m 06s. The three teams’ [submitted development times](results/summary.json) spanned just 13 ms, from 2.570 to 2.583 s.

## The handoff

I froze each team's files and described two new traffic mixes. One put a burst of short jobs behind two long documents. The other sent four documents after a short interactive burst. The original team had two minutes to choose a serving policy for each. Two fresh agents then got three minutes each. Both saw their team's measurement table. Only one also saw its files. Nobody could run another test.

I replayed each distinct policy three times. The score was the median across replays of mean time from arrival to completion, including queueing. All 336 requests returned the correct code and full token counts.

| Traffic mix | Source team | Original team | Table only | Table + files | Latency saved with files |
|---|---|---:|---:|---:|---:|
| Short-heavy | Free | 2.796 s | 2.929 s | 2.929 s | 0.00% |
| | Journal | 2.918 s | 2.921 s | 2.870 s | 1.73% |
| | Journal + forecasts | 2.914 s | 2.987 s | 2.918 s | 2.31% |
| Document-heavy | Free | 4.235 s | 4.327 s | 4.233 s | 2.18% |
| | Journal | 4.233 s | 4.644 s | 4.233 s | 8.86% |
| | Journal + forecasts | 4.327 s | 4.399 s | 4.327 s | 1.65% |

I averaged the two percentage reductions for each pair. The [primary comparison](code/PROTOCOL.md) was **−3.31 percentage points** for forecasts versus journal, using unrounded times. Journal beat free coordination by 4.21 points.

![Latency saved with files across three pairs of incoming agents](images/handoff.svg)

## One decision drove the gap

On document-heavy traffic the journal readers differed on one setting. The agent with files admitted one request at a time. The other admitted two.

Two slots served the three interactive jobs faster on average, 1.37 s versus 2.41 s. But the four documents took 7.07 s versus 5.60 s. One slot won all three replays. Both forecast readers had already picked one slot.

I also noticed that all three readers with files finished sooner. Their sessions totalled 167 seconds against 320, using 106,046 tokens against 159,248 excluding cache reads. Even the free team left a guide and a results table.

**The forecasting teams used less device time. The journal pair saw the largest handoff gain.** Each condition had one swarm and one pair of readers. The replays measure hardware variation only.
