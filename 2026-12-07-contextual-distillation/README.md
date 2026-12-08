# LFM learned which questions Qwen represented similarly. Its answers showed no clear additional gain.

**Date:** 2026-12-07 · **Machine:** local-3090

## Brief

Would a model answer better if the relationships among its hidden states looked more like a stronger model’s? I trained LFM3-1.7B-Base on Qwen3.8-27B’s generated answers, then compared identical adapters given an additional objective at the token immediately before the answer. The objective taught LFM which pairs of questions Qwen represented similarly. In the distillation experiment, LFM generated its answers on its own. A follow-up supplied one Qwen state at inference on each held-out passage and question.

## Headline results

- Correctly matched states raised held-out student–teacher correlation from **0.645 to 0.725**. Free-response F1 moved from **85.05 to 84.59**, a difference of **−0.45 points** (paired 95% interval −2.39 to +1.45).
- Both seeds learned the geometry. Answer quality rose on one and fell on the other. The shuffled-state control gave 0.648 correlation and 85.21 F1. Native LFM scored 66.53 F1.
- Changing the question wording gave the same overall result. On numeric DROP questions every trained adapter scored below native LFM.
- A direct injection at the pre-answer colon scored **62.82 F1** with the correct Qwen state, **32.50** with another question’s state and **66.53** with native LFM. [Direct injection](REPORT.md#can-lfm-use-the-stronger-models-pre-answer-state-directly)

![Held-out state correlation and free-response F1 at both training seeds.](images/effects.png)

Both panels follow the same two training seeds across supervision conditions on 256 questions from 46 unseen SQuAD articles. The report also gives the paired intervals and the separate numeric evaluation. [Full report](REPORT.md)

## Contents

| File | Contents |
| --- | --- |
| [Full report and related research](REPORT.md) | Teacher and student, loss, controls, outcome estimates and scope |
| [Lab notebook](LABNOTES.md) | Predictions, pilot inspection, amendments and observations |
| [Reproduction instructions](code/README.md) | Pinned inputs and commands for extraction, training and evaluation |
| [Estimates](results/summary.json) · [Evidence](results/) | Per-seed scores, paired intervals, trial outcomes and training traces |
