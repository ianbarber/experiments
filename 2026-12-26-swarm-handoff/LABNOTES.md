# Concurrent serving and knowledge transfer

## 2026-12-26 · 20:48 Pacific · Before the first GPU run

I chose concurrent inference to give workers different information worth combining. My hypothesis is that adding quantitative forecasting to a shared journal improves how much an incoming agent can learn from a team's files. I reviewed the two sketches below before starting. The original pair raised the possibility that different initial assignments explain apparent differences in work allocation. I will match the opening assignments. I will measure the live team as well as both incoming readers.

## Two possible figures for review

Invented examples, in percentage points of latency saved by adding team files. These numbers are illustrations only.

```text
                                    0    5   10   15   20
Shared forecasts help               |    |    |    |    |
  Free coordination                 ██                      2
  Shared journal                    ██████                  6
  Journal plus forecasts            ████████████████       16

A journal is enough                 |    |    |    |    |
  Free coordination                 ██                      2
  Shared journal                    ████████                8
  Journal plus forecasts            ███████                 7
```

The first example gives a 10-point advantage to forecasts. The second gives −1 point. For the actual figure show every triplet, including negative values. A provisional meaningful advantage is five points. A paired interval wholly above five supports that size of transfer benefit. An upper bound below five rules it out on this workload. Other outcomes are unresolved. A single triplet cannot settle the question.

I will run one randomized triplet as a feasibility study. One team per condition cannot give a population estimate. I will log pilot failures and stop if either reader can see the wrong data or the forecast workflow is absent. I will fix technical defects and repeat the affected pilot before running the triplet. I will pause on a Kimi quota error.

Before using Kimi I will compare two policies with two slots, microbatch 512 and continuous batching. One dispatches immediately in arrival order. The other gives documents a 1.8 s grace period for interactive arrivals, gives short jobs priority and drains interactive work before admitting documents. A short-heavy case includes an early document pair followed closely by a burst. A document-heavy case starts with interactive jobs and then a wave of documents. I expect the delay to pay off only when it avoids blocking many interactive jobs. Calibration traces are distinct from the sealed evaluation. I will inspect at least 20 outputs before fixing the scoring rule.

I will use three counterbalanced calibration blocks per mix, each with fresh server startup and warmup. The policies must reverse rank, with every block agreeing within a mix, at least 10% faster relative to the slower median on each mix, relative median absolute deviation at most 2.5% per cell, no incorrect codes, and overlapping requests. If the serving task fails these checks after any engineering fixes I will stop this workload and record the miss. No search for a different schedule after observing the effect.

## 20:50 · First concurrent trials

I paused the three services using the render device. I inspected the beginnings of 23 actual outputs across five initial probes. All retrieved the right six digits and returned the full requested lengths. Several explanations attributed the answer to a different numbered record. I fixed correctness to the first six-digit value, full fresh input and exact generation length. Explanatory text is ungraded. Two short requests began at 1.7 and 10.3 ms in slots 0 and 1, both finishing around 700 ms. Later short requests waited over a second before admission. I saw the four-slot probe use all four slot IDs. I will use the mean of scheduled-arrival-to-completion durations including that wait. I am proceeding to the prespecified calibration.

## 20:53 · Calibration decision

All 96 calibration requests passed. Median mean response time on the short-heavy trace fell from 5,637.763 ms to 3,097.045 ms with the grace period and drain policy. On document-heavy traffic immediate FIFO took 5,234.314 ms versus 6,367.815 ms with the same guard. All three blocks agreed in both directions. Relative MAD stayed under 0.4% per cell. I am going ahead with the mechanical pilot. The two policies deliberately test different scheduling trade-offs and show sensitivity to the mix. They do not establish how hard it will be for a reader to choose well.

## 20:56 · Kimi pilot

I observed one coordinator and three workers. Each specialist recorded an advance forecast and measured a correct trace. The coordinator tested the mixed trace and froze the files after 59.246 s. The coordinator and both independent readers submitted both policies. Reader prompts and common inputs matched byte for byte. The table reader received no shared files. The other received three. The pilot consumed 444,941 tokens including cache reads. I excluded the pilot and retained the protocol. I extended the quota detector to check worker errors as well as the main CLI before freezing the comparison.

## 20:56:45 · Freeze

I froze the controller, tasks, seeded prompts, endpoint and decision rules before randomizing the three-condition run with seed 60104336161104. The draw put free coordination first, journal second and forecasts third. The reader with files goes first only for free coordination. The two journal arms have the same reader order. The pilot does not enter these results.

## 20:56:46–21:13:28 · Free coordination

The three initial specialists found different preferred slot counts among their three probes each. Documents favoured one, the short burst two and concurrent generation three. Trial 11 on the default mixed trace took 3,064.459 ms. Trial 13 reached 2,591.190 ms at 172.226 s. Trial 25 was already the policy later submitted. A repeat at trial 59 measured 2,578.255 ms. All 61 trials were valid, including 34 mixed trials. The scorer was occupied for 582.956 s.

I saw individual worker notes accumulate and then the team distilled them into a short guide and a table. Its snapshot at 937.851 s contained two files, 8,755 bytes. The team chose different slot counts and delays on the two new mixes. The live decision was recorded at 995.771 s. I took this as evidence of spontaneous documentation. It makes the comparison with compulsory journaling more specific. I kept both files for the first reader and the same automatic measurements for both.

## 21:13:28–21:15:27 · First handoff

I checked the input manifests and the original coordinator table. The reader with files requested both files. It finished its session in 31.887 seconds. The reader with only measurements finished in 86.513 seconds. On the short-heavy mix the readers made identical decisions. On the document-heavy mix both chose one slot and zero grace but differed on microbatch and priority. I locked the decisions and moved to the journal team. The session lengths alone do not show whether the extra material improved deployment quality.

## 21:15:27–21:30:09 · Shared journal

The journal team also completed 61 trials, all valid. Its 29 mixed trials began with a 3,049.994 ms default. Trial 12 took 2,710.443 ms at 183.271 s. The team changed its selection from 18 to 47 to 56. The last two had the same settings, two slots, microbatch 2,048, continuous batching, drain and no document grace period. That last setting differs from free coordination. The selected measurement of 2,583.266 ms was within 6 ms of free coordination's selected time. The scorer was occupied for 558.987 s.

I found a shared journal, results, a guide and two helper scripts in the snapshot. The team froze at 801.265 s. It chose a 1,800 ms grace period for short-heavy arrivals after seeing the changed mix, and none for the document-heavy one. It submitted at 876.260 s. The original teams used similar development policies but made different short-heavy decisions. I kept the decisions sealed from the readers and continued.

## 21:30:09–21:33:51 · Journal handoff

The table reader finished in 131.362 seconds and the file reader in 89.773 seconds. The latter requested the guide, journal and results. They differed on both proposed policies. They agreed on using continuous batching and draining interactive work before documents but chose different slot counts on each mix. I verified the matching common materials and proceeded to the final team without replaying the choices.

## 21:33:51–21:48:43 · Journal plus forecasts

The last team produced a shared journal, structured results, a trial helper, a numerical model, a model description and a summary. The model included a similarity function for comparing candidate policies with past measurements. The three opening forecasts were all high. All 30 trials carried forecasts at queue entry and all completed correctly. The median absolute percentage error was 6.77%. The first ten had median error 24.58% compared with 1.80% in the last ten. The later tests were increasingly local so I cannot attribute that difference solely to model revision.

The default mixed run took 3,068.720 ms. Trial 12 passed the 10% threshold at 305.775 s. The team first tested its selected policy at trial 18 and submitted its repeat, trial 28 at 2,570.035 ms. It used two slots, microbatch 512, continuous batching, drain and 500 ms document grace. Fourteen of its trials were mixed. The scorer was occupied for 271.306 s. The team froze at 850.491 s with 168,802 bytes across six files. It used about half the device time of either earlier team. Its agent session still lasted about as long as the journal session. I continued to the last reader pair.

## 21:48:43–21:51:11 · Forecast handoff and locked scoring

The measurement-only reader finished in 102.351 s. The reader with files finished in 45.188 s. I found read requests for the summary and model description. I cannot establish whether the reader reasoned from the model or simply adopted a recommendation. The two readers agreed on every policy field except microbatch size, 512 with measurements alone versus 1,024 with the extra files on both mixes. I recorded both decisions.

All nine sessions made their choices before the first replay. The extra files coincided with shorter reader sessions in all three conditions. I noticed this pattern before reviewing the replay results and will label it exploratory. The 18 choices resolved to seven distinct short-heavy and five distinct document-heavy policies. I am scoring each distinct choice in each of the three interleaved blocks.

## 22:00:22 · Replays and stopping decision

I finished 36 replays with all 336 requests correct. I restored the paused services and checked each. I recomputed the handoff comparison from scheduled arrivals and completion timestamps, matching each decision directly to a full hardware configuration. The result agreed to within 0.00001 percentage points with the table calculation using rounded trace means.

Giving the incoming agent the team's files coincided with average latency reductions of 1.088% for free coordination, 5.296% for journal and 1.981% for journal plus forecasts. The primary contrast was −3.314 percentage points. This resembles the second sketch. I cannot claim that the journal is generally sufficient on the basis of one triplet.

I checked the influence of individual choices. On document-heavy traffic the two journal readers differed only in slots. Two slots improved the interactive burst but slowed the four documents enough to lose on the overall mean. That one case gave the journal a large gain over its own table reader. The forecasting team's table reader had already chosen one slot. This makes differences between individual readers a plausible part of the explanation. I see no advantage for the forecast instruction on this triplet. I stopped at the planned feasibility endpoint.

## 2026-12-27 · Forecast comparison after the run

I compared the swarm’s forecasts with copying a previous latency measurement. Trials 1, 2, 3 and 10 opened the four workloads, leaving 26 matched trials. I used only results available before queue entry. I counted differences across the five policy fields and broke eight ties by most recent completion. This simple rule gives 5.22% median absolute percentage error against 4.96% for the forecasts. The 6.77% figure includes all four opening trials. The small gap on matched trials gives little evidence of added predictive accuracy.
