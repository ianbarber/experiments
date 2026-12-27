# Tune LFM3 inference on Strix Halo

Find one llama.cpp configuration that minimizes the **sum of wall times** for two independent single-user requests. The device is a Ryzen AI Max+ 395, 16 cores / 32 threads, Radeon 8060S gfx1151, 128 GB unified memory, Linux, ROCm 7.2 and Mesa RADV. Source for the pinned build 7b923e60 is read-only at /source. You have Python 3 standard library, bash, jq and rg. Work in /work, shared by your team.

The Q8_0 LiquidAI LFM3-1.7B weights, request processing and scoring are fixed. Each request retrieves a six-digit code buried in a long synthetic log, then continues for exactly 64 greedy output tokens including the code. Inputs are pretokenized. The scorer requires the first six-digit answer to be correct, zero reused tokens, full input length and full output length. It measures wall time from local request to complete response. Server startup and one 1,024-token warmup are outside scored time but consume search time. No prefix reuse, speculative decoding, truncation, changing weights, answer shortcuts or batching separate requests together. The context window is 17,408 with one slot. A separate evaluation uses unseen logs between 4k and 16k tokens. Use a single robust configuration for every length.

## Tools

Run these from any shell. All commands return JSON.

- `bench status` shows elapsed and remaining seconds, outstanding requests and current submission.
- `bench run default.json --label first` starts one full dev trial on 4,096 and 12,288 tokens sequentially.
- `bench run '{"threads":8}' --suite short --label probe` tests just 4,096. Choose `long` for 12,288 or `dev` for both. Only correct dev trials qualify for submission.
- `bench history` returns all completed trials. A single external GPU queue serializes calls across every worker. It accepts at most five outstanding requests. Avoid flooding it. Each trial has an 85-second timeout. A failed run counts toward the limit.
- `bench submit 3` selects an existing valid dev trial by number. Only the coordinator submits. The last successful submission wins. If none is submitted, the fastest valid dev trial is selected automatically. You can replace a submission until time runs out.

The reference in reference.json is a median of three default runs. Smaller wall_ms is better. The per-request breakdown includes prefill and decode rates, wall time and correctness. A few percent can be measurement noise. Check reproducibility. Plan for server startup and any queue wait. Don't count on a final response after timeout.

## Search space

Pass a JSON object or file. Missing keys inherit default.json. Read schema.json for allowed bounds, cache types and environment names. No other options are accepted.

- engine is rocm (installed ROCm build without Flash Attention), hip (same source with ROCm Flash Attention compiled in), or vulkan (Mesa RADV). The hip build compiles the 32x1 and 64x1 F16 MMA attention specializations at -O0 due to a compiler issue. Other kernels use Release settings.
- batch and ubatch are logical and physical batch sizes. ubatch must be at most batch. threads and threads_batch control CPU threads. layers is GPU layer count, with 99 meaning all. poll controls CPU polling.
- flash is auto, on or off. k and v select KV data types. Some combinations may fail, fall back or give wrong answers. swa_full, kv_offload, op_offload and repack are booleans.
- env is an optional map of listed variable names to strings "1" or "0". Some flags are presence based. Omit a key to unset it. Support depends on backend.

Only use bench for hardware access. Keep your work inside /work. Do not inspect credentials, CLI state, processes or anything outside /work and /source, use the network, alter the harness, or run unrelated tools. You may write scripts, test ideas and share notes freely within /work.
