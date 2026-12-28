# 31 fewer hardware trials, 10 ms apart at the finish

I asked two Kimi K3.2 Flash swarms to tune LFM3-1.7B Q8_0 on one Strix Halo. Both could share files and measurements. One also had to [forecast latency](code/PREDICTION.md) before each trial, compare prediction with outcome and update a shared model.

**The forecasting swarm ran 86 trials against 117, used twice the tokens excluding cache reads and finished 10 ms slower on the held-out workload.**

## Both found Vulkan on trial two

Each swarm had a coordinator, three workers, an isolated workspace and a serial hardware queue. Control ran first by random draw. Each had up to 30 minutes and 120 trials to minimize combined response time on two requests with 4,096 and 12,288 input tokens.

I replayed each submission seven times on three unseen logs with 6,144, 10,240 and 16,384 input tokens. Each request had to process the full uncached input, generate 64 tokens and return the correct six-digit code. Both passed all 21 checks.

| Configuration | Replays | Median | Mean | Range |
|---|---:|---:|---:|---:|
| Installed ROCm, Flash Attention compiled out | 3 | 24.105 s | 24.106 s | 24.102–24.110 s |
| HIP with Flash Attention | 3 | 17.885 s | 17.876 s | 17.845–17.897 s |
| Stock Vulkan | 3 | 9.142 s | 9.153 s | 9.109–9.209 s |
| Control | 7 | 8.662 s | 8.662 s | 8.599–8.760 s |
| Forecasts | 7 | 8.672 s | 8.662 s | 8.447–8.799 s |

Both teams raised Vulkan's microbatch from 512 to 2,048. Their final settings differed only in logical batch size, 4,096 for control and 8,192 for forecasts. Both cut about 5% off stock Vulkan latency. The [primary ratio](code/PROTOCOL.md) of control to forecast medians was 0.99885. Forecasts won three of seven blocks.

![Seven paired replays of the two submissions](images/replays.svg)

## Who got there first?

Development speedups use the installed build's 11.994 s median. Times run from launch. Tokens count completed calls across the swarm, including cache reads.

| Event | Control | Tokens | Forecasts | Tokens |
|---|---:|---:|---:|---:|
| First 1.1× | 0:38 | 258,137 | 1:29 | 305,851 |
| First 2× and 2.5× | 0:47 | 315,203 | 1:37 | 326,146 |
| First 2.7× | 5:27 | 872,697 | 3:50 | 1,124,850 |
| First test of submitted settings | 3:39 | 761,874 | 3:50 | 1,124,850 |
| Fastest development run | 10:43 | 2,067,768 | 15:18 | 7,577,264 |
| Search ended | 20:11 | 3,802,182 | 19:23 | 10,270,454 |

Forecasts crossed 2.7× 97 seconds earlier. Control tested its final settings 11 seconds earlier. Repeats of those settings ranged from 4,350 to 4,472 ms, straddling the 4,442 ms threshold.

## Where the time went

The forecasting team occupied the device for 741 s against 992 s and used 554,625 tokens against 273,667 excluding cache reads. All 86 trials had advance forecasts. On the 80 trials with a previous measurement for the same backend and workload, median absolute error was 1.16% for the model and 1.22% for reusing that measurement.

Looking back, I counted trials queued after the first Vulkan result. Control spent 32.4% of subsequent device time on other backends. Forecasts spent 11.9%. Control had already assigned about 22 trials per worker by backend. The forecasting coordinator allowed 12 and gave one worker multiple backends.

The queue alone cannot separate learning from the initial division of labour. In the [concurrent serving experiment](../2026-12-26-swarm-handoff/REPORT.md) I matched those assignments and tested what a new agent could learn from the files.
