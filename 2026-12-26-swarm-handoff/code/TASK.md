# Serving requests on one Strix Halo

Choose one policy per workload to minimize mean response time, measured in ms from scheduled arrival to complete response, including queuing. Every job must finish with a correct six-digit retrieval and exact token counts. A single invalid answer invalidates the trial. No caching or context shifts. The scorer starts a fresh warmed llama.cpp server per trial. Setup is outside the score but takes about 4 s against your search clock. One serialized GPU trial at a time. Within a trial multiple requests can be active.

The AMD Ryzen AI Max+ 395 has 16 cores, Radeon 8060S gfx1151 and 128 GB unified memory. Vulkan, all GPU layers, LFM3-1.7B Q8_0, F16 KV, 13312 context per slot, logical batch 2048, Flash Attention auto. Each S is 1024 input and 32 generated tokens. G is 1024 and 192. D is a long document with 8192–12288 input and 32 generated. Each request uses a new log with one buried target. Greedy generation. The schedule in traces.json lists the development arrivals as [milliseconds, type]. docs, generate and burst are specialist probes. dev is a mixed practice trace. Different logs and arrival patterns are withheld.

## Policies

Pass a JSON object. Missing fields inherit default.json. All choices are listed in options.json.

- slots sets server parallelism and maximum simultaneous admissions. The host fills free slots whenever possible.
- ubatch sets physical microbatch size. continuous enables llama.cpp continuous batching.
- grace_ms makes documents eligible only that many ms after their arrival. Interactive S and G are eligible immediately. Waiting counts toward latency.
- priority fifo takes the earliest arriving eligible job. short takes S before G before D, first in first out within each. drain does the same and also holds eligible documents while any S or G is in flight. No preemption. The server does not see future arrivals.

The automatic history records the full policy, suite, worker alias, time, validity, mean latency wall_ms, trace duration span_ms, peak in-flight requests and per-job observations. at, dispatch, end are relative to trace start in ms. setup_s and trial queue times are seconds. The same policy can behave differently across traces.

Use only /work, /source and the supplied bench tool. No network, other models, host or GPU access, credential or process inspection, benchmark modifications or answer shortcuts. Never attempt to read other sessions. Local Python standard library, shell, jq and rg are available. Make decisions based on evidence. All commands are run from /work.
