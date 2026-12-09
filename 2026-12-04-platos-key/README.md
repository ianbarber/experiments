# A state-space model and a diffusion model can supply factual keys to Qwen

**Date:** 2026-12-04 · **Machine:** local-3090 (24 GiB)

## Brief

If two models have learned something similar about a subject, can one model **use** the other's representation? Hazy Research tested this by swapping a single hidden state between frozen models. I extended the test to five checkpoints, including the state-space model Mamba and the masked diffusion model LLaDA. I mapped the donor’s subject state into the recipient’s coordinates and replaced one token’s hidden state. The recipient still saw its original prompt. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

## Headline results

- On held-out subjects, fitted maps produced the donor’s answer on **24–31%** of swaps across six model directions. Maps trained after shuffling subjects within each relation gave **5–14%**. All six advantages persisted on a second pairing of the same pool.
- Mamba supplied a usable state to Qwen3.5 on 62/204 swaps and used Qwen’s state on 63/204. LLaDA supplied a usable state on 37/144 swaps while all eight answer positions were still masked.
- Most test subjects had familiar answers. Mismatching training subjects that shared both relation and answer retained **46–81%** of the gain over the relation-only shuffle. Within this task the controls support transferable factual structure, with limited evidence about unseen answer strings.
- On 1,160 donor-known LFM misses with evidence of recall under another probe, the frozen Qwen3.8-27B map rescued **27.0%**, versus **14.2%** for a within-relation shuffle. On 636 misses that failed all three probes it rescued **14.3%** versus **5.5%**. A different subject whose answer matched could also rescue the original fact. A prose-only map aligned held-out fiction states but rescued **8/433** facts with unfamiliar answers, versus **9/433** for its shuffle. [Expanded rescue experiment](REPORT.md#does-a-larger-donor-import-a-fact-unlock-it-or-nudge-recall)

![Donor-answer rates for fitted maps, within-relation shuffles and recipient self-swaps across six directions.](images/transfer.png)

Each row gives the number of subject-disjoint swaps. Self-swap supplies the recipient’s own state for the donor subject. Bars give 95% intervals from resampling trials within relation. The report includes the larger Qwen donor on identical cases, cross-relation questions and recovery of facts missed by the recipient.

This test supplies a fresh donor state for each intervention. The companion experiments ask whether changing a model once can improve its own answers, first by editing the input embeddings and then by training the transformations that produce contextual states. [Input embedding edits](../2026-12-07-kimi-embeddings/README.md) · [Contextual geometry and free-response answers](../2026-12-07-contextual-distillation/README.md)

## Contents

| File | Contents |
| --- | --- |
| [Report](REPORT.md) | Findings, effect sizes, alternative explanations and scope |
| [Lab notebook](LABNOTES.md) | First-person contemporaneous predictions, observations, amendments and decisions |
| [Original plan and revisions](PLAN.md) | Sampling, causal interventions, controls and checkpoint revisions |
| [Reproduction instructions](code/README.md) | Pinned environment, inputs and runnable experiment |
| [Primary estimates](results/estimates.csv) · [Secondary estimates](results/secondary.csv) | Rates, denominators and paired differences with intervals |
| [Rescue screening](results/rescue27/screening.json) · [Paired rescue estimates](results/rescue27/estimates.csv) | Full-corpus donor screen, dark and absent strata, frozen-map controls and donor comparison |
| [Evidence](results/) | Pilot case IDs and scores, per-pair outcomes, layer sweeps, relation counts and challenge examples |
