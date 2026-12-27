# Lab notebook · Does a shared model help a swarm tune inference?

I reconstructed this entry on 2026-12-26 after the run, using the frozen launch materials, build output, pilot records, timestamped trial and usage records, and replay measurements. Times below are Pacific time. I wrote the protocol before the two searches, after initial GPU work. I did not draw the two outcome sketches, set a minimum meaningful difference or write program-level stopping criteria before starting. I have left those gaps visible.

## 2026-12-26 · 10:55–10:58 · Establishing the task

I wanted to know whether a team that predicts the result of each change learns its way to a faster configuration. A lower held-out median would favour that team on this attempt. I also wanted to know how much time and how many inference and agent tokens it took to get there. I used Codex for orchestration and the native Kimi Code swarm tool for the searches.

I settled on LiquidAI LFM3-1.7B Q8_0 and Kimi K3.2 Flash after checking the available models. I found working Vulkan and ROCm builds of llama.cpp on `strix-halo`. The installed ROCm build had Flash Attention compiled out. I set aside the GPU by pausing other workloads. I kept a list for restoration and confirmed the device went idle. I chose Bubblewrap after verifying that a fresh namespace could reach the AMD render device.

I used synthetic dispatch records, hid a six-digit code among distractors, and tried 4,096 and 12,288 input tokens. The first runs took about 3.04 and 8.99 s including 64 generated tokens. The answers contained the right codes. The text that followed sometimes described the wrong record. I decided to score the code alone and keep output length fixed. An orchestration restart interrupted the long preflight. I checked which processes had survived, retired the test server and continued from the saved files.

## 10:59–11:04 · Fixes before the comparison

I pinned the weights and took clean source from llama.cpp revision `7b923e60af99239b876f33c192b736623ab573cf`. I kept the installed build as the starting point and added a HIP build with Flash Attention available. The compiler rejected two F16 MMA specializations on gfx1151 with an illegal register-class error at both `-O3` and `-O1`. I built just the 32×1 and 64×1 specializations at `-O0` and left the rest at Release settings. That makes the HIP timing specific to this build.

The first maintenance-log case exposed a scoring problem. The model spent its entire 64-token budget reasoning and never emitted the number. I added the same answer stem to every prompt, ending in “The [field] is”, and regenerated the fixtures. The three longer cases then passed. I retained the original failure in my private records. These cases were hidden from both swarms, but I had used them to debug the benchmark.

A detached launcher could not bring up loopback in the new network namespace. I switched to a terminal session where that operation worked. I tested the queue with competing clients. It serialized the jobs, refused the hidden suite and rejected invalid or partial submissions. I proceeded once those checks passed.

## 11:04–11:07 · Validation and pilot

I timed the installed development reference at 11,998.367, 11,993.705 and 11,989.055 ms. The HIP variant took 9,149.827, 9,180.648 and 9,160.224 ms. The first stock Vulkan run took 4,619.594 ms. That was a warning that one backend switch could dominate the result. I kept all three same-session references in the final evaluation. Only the installed reference appeared in each team's initial workspace.

My first CLI launch combined incompatible prompt and automation flags. It failed before a model call. I removed the redundant flag. The next pilot used two workers, one short benchmark at 3,023.28 ms and a full development submission at 11,973.627 ms. The workers shared files successfully. My usage summarizer then called `len` on a generator. I fixed the counter, added a regression test and recovered all 11 calls from their original records. I excluded the pilot from the comparison.

At 11:07:14 I froze the [protocol](code/PROTOCOL.md), brief, scorer, reference measurements and replay schedule. I randomized the order with a recorded draw of 221749717855789. Control went first. The 30-minute and 120-trial ceilings applied separately to each team. I gave them one coordinator and three workers each. I let them stop early. The deadline applied to search, with final scoring afterward.

## 11:07:25–11:27:37 · Control

The workers divided the backends and kept notes. Trial 2 reached 4,626.826 ms with stock Vulkan at 46.657 s. Two attempts failed because quantizing the value cache required Flash Attention. They consumed the trial budget and stayed in the failure count.

Trial 22, at 218.639 s, had the exact settings later selected. I initially read the 2.7× crossing on trial 34 as the moment control reached the fast region. I revised that interpretation when I saw how the five measurements of the selected settings spanned 4,350.486–4,472.090 ms. Those settings straddled the threshold. The team first submitted trial 39, switched to 62 and reaffirmed 62. It finished after 117 trials. I kept the submission fixed and started a fresh workspace for the other team.

## 11:27:47–11:47:10 · Shared prediction model

The team wrote a shared decomposition of prompt and generation time and a helper that recorded numerical forecasts and rationales before calling the scorer. It queued its first trial at 78.233 s, compared with 25.920 s for control. Trial 2 took 4,618.219 ms on stock Vulkan against a 10,500 ms forecast. Trial 18 reached 4,399.801 ms at 229.945 s.

The coordinator revised the model after the first 36 trials. The next version incorporated a finer sweep of batch sizes. A final temperature term came after trial 86. I treat it as a retrospective explanation. The team submitted trial 18, then trial 37 with the same settings. Its fastest single trial, 67, took 4,344.441 ms with a different microbatch. I kept the submitted configuration. Both teams had tested their eventual selections inside four minutes.

I matched 86 forecasts to 86 trials using label, configuration, suite and timing. I added a retrospective comparator using the last available result for the same backend and suite. Its median absolute percentage error was close to the team's. This comparison was exploratory. Later forecasts concerned increasingly similar settings.

## 11:47–11:54 · Replays and decision

I finished the three shuffled blocks and four head-to-head blocks at 11:53:18. All 69 requests across 23 suites passed the code and length checks. I reconciled 263 usage records with completed calls and checked that the two searches had no overlap. I brought the paused workloads back and verified they were running.

The difference between the two latency medians was 9.987 ms. The mean of the seven paired differences was −0.420 ms, with prediction minus control as the sign convention. The faster team changed across blocks. Prediction used 31 fewer trials and occupied the benchmark for about 251 fewer seconds, but it spent 2.70× the total tokens. I stopped the comparison at the planned endpoint. I see no clear winner on held-out latency and no basis for a general claim from one pair.

## 16:32 onward · Reconstruction

I reread 30 held-out continuations from the first two replay blocks. Correct codes often came with an incorrect record identifier in the explanation. This confirms how narrowly to read the retrieval score. I kept the original metric and included the complete threshold table in the report. I regenerated the figure and numerical summaries from compact tables without the agent sessions.

## 17:03 · Retrospective check on division of labour

I went back to the original task assignments and queue timestamps because the two searches had spent different amounts of device time. I chose the first correct full Vulkan result as a common event after seeing the winning backend. I counted only trials queued strictly later. Already queued trials could not have responded to that result. Other backends accounted for 36 of 112 new trials in control and 10 of 82 in prediction, or 32.4% and 11.9% of subsequent scorer time. I kept failures and probes in those counts.

My first thought was that a useful result might have spread faster in the prediction team. I checked the initial assignments. Control divided work by backend and allowed about 22 trials per worker. Prediction allowed 12 and one worker could move between backends from the outset. I also found per-worker notes in both teams and a duplicate check in the prediction team's helper. I cannot infer a learning event from these timings. I kept this as a post hoc description of allocation and left the original endpoint and verdict unchanged.
