# Where does moving LFM’s input embeddings toward Kimi help?

**Date:** 2026-12-07 · **Machine:** local-3090

## Brief

I used Kimi-K3.1-Pro to predict held-out token embeddings in LFM3-1.7B-Base. The tables shared measurable structure. To learn whether that structure improved LFM, I edited the **input** vectors, kept the native output head and let LFM answer on its own.

## Headline results

- The prespecified 25% blend reduced ARC-Challenge accuracy by 3.33 points. A smaller 10% blend across all 56,613 shared rows improved multiple-choice performance. A subsequent ablation found that ten token types reproduced the gains. A later split localized the gain further. Editing `Question` and `Answer` alone gained **2.90 points** on ARC-Challenge and **7.00** on OpenBookQA. Editing A–E, colon, period and newline alone gave −0.43 and −1.00 points. Editing the other 56,603 matched types alone gave lower point estimates than native LFM on all three original benchmarks.
- Direction mattered. On ARC-Challenge, the Kimi format edit scored **71.59%**, versus **69.45%** for native LFM, **68.58%** averaged across five same-size random edits and **37.03%** for the reversed edit. A direction constructed entirely from LFM’s own vocabulary gave **71.67%**. A second donor, Qwen, also produced comparable scores.
- A small part of the actual Kimi edit carried most of its effect. Projecting it onto the axis defined by LFM’s own vocabulary mean retained **3.90% of squared angular displacement**. This component alone gave **72.27%** on ARC-Challenge. The much larger perpendicular component gave **69.62%**. The pattern recurred on ARC-Easy, CommonsenseQA and a fresh OpenBookQA test.
- A calibration set identified another ten rows that gained **2.82 points** on ARC-Challenge. The broad Kimi edit gave **−0.49 points** on story endings and **−0.78** on subject–verb agreement. On story endings, keeping the same step sizes and using LFM’s own vocabulary mean instead gained **2.25 points**.

![Full and decomposed embedding edits, compared with native LFM on ARC-Challenge and OpenBookQA.](images/attribution.png)

The figure shows paired question-bootstrap intervals on two answer-letter benchmarks. The donor-free control establishes that LFM contains enough information to construct a useful edit once the ten token types and the intervention have been identified. The [contextual experiment](../2026-12-07-contextual-distillation/README.md) examines what happens when the later representations are trained to agree.

## Contents

| File | Contents |
| --- | --- |
| [Full report](REPORT.md) | Dose sweep, token discovery, transfer across tasks and story-context test |
| [Lab notebook](LABNOTES.md) | Predictions, observations and when the follow-ups were chosen |
| [Reproduction instructions](code/README.md) | Environment, model inputs and run commands |
| [Initial estimates](results/summary.json) · [Token ablations](results/followup/summary.json) · [Donor attribution](results/attribution/) · [Transfer and context](results/discovery/summary.json) | Paired results and per-question choices |
