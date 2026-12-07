# Ten format tokens reproduced the benchmark gains from editing LFM’s input embeddings

**Date:** 2026-12-07 · **Machine:** local-3090

## Brief

Can LFM3-1.7B-Base use Kimi-K3.1-Pro’s input embeddings to answer questions better on its own? I mapped 56,613 shared token types into LFM coordinates, shifted their input vectors, and evaluated LFM with its native output head.

## Headline results

- The primary 25% shift cost 3.33 accuracy points on ARC-Challenge and gained 0.21 on ARC-Easy. A secondary 10% shift gained 2.05 and 2.02 points, and gained 5.57 on a subsequent CommonsenseQA check.
- Editing just ten token types used by the prompt reproduced the 10% gains. They were `Question`, `Answer`, A–E, colon, period and newline. Editing the other 56,603 shared types alone gave lower scores than native LFM on all three sets.
- Shuffled target directions with matched displacement sizes also reproduced the gains. On 15,555 tokens of ordinary prose, the aligned change in mean negative log likelihood was −0.019 nats per token (95% interval −0.066 to +0.008).

![Paired accuracy changes for aligned, shuffled, format-only and other-token edits.](images/format.png)

All three benchmarks used the same answer-letter prompt. Intervals resample questions within benchmark. The shuffle and token-type ablations at 10% followed the initial ARC results.

## Contents

| File | Contents |
| --- | --- |
| [Full report](REPORT.md) | Design, all doses, ablations and interpretation |
| [Lab notebook](LABNOTES.md) | Predictions, observations and follow-up decisions |
| [Reproduction instructions](code/README.md) | Environment, pinned inputs and commands |
| [Primary results](results/summary.json) · [Follow-up results](results/followup/summary.json) | Counts, paired intervals and per-condition estimates |
