# Cross-family factual transfer

## Hypothesis

On held-out facts both models recall, replacing the recipient's last subject-token residual with the donor's mapped residual recovers a substantial fraction of the recipient's own self-swap effect across architecture families.

Cheng et al. report median transfer of 41%, self-swap of 55%, and median pairwise retention of 73% across 20 ordered pairs. Our first question is how much of that causal effect survives a change of sequence mixer. The statistical unit is a held-out swap, and the generalization claim is specific to each ordered checkpoint pair. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

## Pilot and dataset

Use the CounterFact canonical prompt, subject, relation and true target. Discard the proposed rewrite. Deduplicate facts, group known aliases and duplicate subjects before splitting, and reserve a disjoint pilot. Read 20 greedy plain-text continuations per model sampled across relations before fixing the scorer. Record examples of multi-token names, leading articles, aliases, and answer-boundary failures. If a dataset label is merely the start of a longer name, mark it ambiguous or supply an audited complete alias before freezing the scorer. Document amendments before layer selection. [CounterFact](https://rome.baulab.info/)

Preliminary endpoint is whether a greedy completion starts with the complete donor answer at a word boundary, after case, whitespace and Unicode normalization and frozen aliases. Generate up to 16 new tokens. Keep malformed responses as misses. Record both native recalls before filtering. Split by subject group (60/20/20, seed 42) before any fitting. For each model pair, retain facts correctly completed by both. Match different subjects with disjoint accepted answers from the same relation and, where feasible, the same template. Reserve disjoint donor/recipient subject pairs in validation and test, without subject reuse within a split. Publish eligible counts by relation, distinct targets and the total attrition. Report direct recall and coverage beside conditional transfer.

## Intervention and controls

Use the post-block residual at the last token overlapping the subject span in each model's own tokenizer. Require at least one downstream prompt token. Verify offsets on actual decoded prompts, including multibyte characters. Patch only that position during prefill, then let all downstream layers and answer generation run normally. Check identical-subject writeback against native output. For Mamba, hook the residual passed to the next block and recompute the downstream scan over the prompt. Its per-layer recurrent state is a different intervention. Check cached vs full recomputation on a small batch.

Center training keys, take the thin SVD of recipient-by-donor cross-covariance, use its polar factor and multiply by the recipient/donor centered Frobenius norm ratio. Log centered numerical rank and singular spectrum. The primary checkpoints all have width 2,048. Aim for at least 2,049 independent training subjects and inspect rank. If the full rotation is underdetermined, label the full-width question unresolved and run the predefined 256-PC map only where both training ranks support it. Fit both PCA bases exclusively on training keys.

Try the block nearest 1/8, 1/4, 3/8 and 1/2 of each model's depth. Select one layer pair by validation transfer, breaking ties by shallower recipient then donor. Record block types. On exactly the same test prompts at those layers evaluate native, recipient self-swap, fitted map, random orthogonal map with matched scale, and a map fit after permuting subject correspondences within each training relation. Apply the same validation selection budget to the shuffled map as a sensitivity check. All controls run in the same session. Keep the incorrect recipient answer and other completions in the denominator. Compare directions on the same subjects and swap assignments where feasible.

## Predictions and analysis (amended before inference)

The kickoff sketch predicts about 35% fitted, 5% shuffled and 50% self-swap. Estimate every measurable direction. Use the self-swap curve, training rank, overlap and error inspection to investigate surprises. These predictions carry no pass/fail threshold.

- Report N, all absolute success rates, paired percentage-point differences, relation-level breakdowns and a 95% interval for each contrast. Resample disjoint subject pairs within relation 10,000 times. Report both seeds 42 and 43 for pairing and shuffled/random controls on the same locked split. Treat the second pairing as sensitivity and keep intervals separate. Publish all attempted directions. Conditional intervals describe these checkpoints and the observed relation mixture.
- Main contrast is the fitted minus shuffled response on identical pairs. Report both the absolute rates and same-layer self-swap.
- Test whether the donor supplies a subject or an anticipated answer. Among held-out subjects with two known relations, extract the donor key under relation A and ask the recipient for relation B on a different subject. Require distinct answers, an explicit donor relation cue before the subject, and independent native recall of both relevant facts. At the already selected layers compare these keys with ordinary same-relation donor keys and shuffled keys on identical trials. Score both the correct relation-B answer and intrusion of the donor’s relation-A answer. Report available N even if too small for a precise estimate.
- If both directions support transfer, use the same locked tests to measure compression at 16, 64 and 256 training PCs. Where the three base models have adequate three-way overlap, fit Mamba → LFM → Qwen and Mamba → Qwen on identical training facts and compare on the same test facts, with a common intermediate layer and matched endpoints selected on validation. Run these as secondary tests only.
- For a large Qwen donor, fix the LFM recipient and compare small and large Qwen on their three-way common facts. Post-training, size and any change of precision are joint changes. Interpret that run as extension to a checkpoint. For diffusion, use one fixed mask canvas independent of target length and the same noise step for every item. Obtain donor recall by independent full denoising, then extract only at the initial all-answer-masked pass. Hold recipient, template, subject split and random seeds fixed. A mask-length leak or insufficient stable native recall closes this arm.
- Rescue of missed facts needs a different denominator. Only after establishing ordinary transfer, take held-out donor-known/recipient-missed facts, verify independent evidence of recipient knowledge with a frozen paraphrase or few-shot prompt, then patch the same subject under the original prompt. Compare recovery against the shuffled map on the same verified misses, reporting both the screened and verified counts. Analyze separately from changing one known answer into another.

## Checkpoint revisions for the proposed runs

| Model | Revision |
| --- | --- |
| [LiquidAI/LFM3-1.7B-Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base) | 52affabf8b04f9e77dda82287582feff984472a0 |
| [Qwen/Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) | b1485b2fa6dfa1287294f269f5fb618e03d52d7c |
| [state-spaces/mamba-1.4b-hf](https://huggingface.co/state-spaces/mamba-1.4b-hf) | 6e46eae61c27280517feef46f536d16b91076f08 |
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 37561816e66b5b9153b1b64c10968c18c1e6f4a0 |
| [GSAI-ML/LLaDA-8B-Base](https://huggingface.co/GSAI-ML/LLaDA-8B-Base) | 0f2787f2d87eac5eed8a087d5ecd24277e6255b2 |
