# Lab notes · 17 December 2026

I started this log before running the attention intervention. I reconstructed the training background from the previous day's saved models, input fingerprints and logs. I used Codex to help with implementation and analysis on local-3090.

## 15:02 PT · Before intervention

I have five small decoders trained from scratch on web text interleaved with synthetic US place–state statements. I chose the final models that saw each place in four constructions. I had seen the accuracy breakdown by construction from that earlier study. I chose this pair because one form worked much better, both have the same length and place position, and both finish on the same token. This is a targeted diagnostic on those models.

I read the first 24 saved predictions from the first seed. “X can be found in” chose Florida for all 24, including Seattle and Milwaukee. “X is located in” gave Washington and Wisconsin for those two but also made mistakes, including Michigan for Boston. Always returning a common state can look good for a few places. I want to know whether the correct state can outrank the other 49 when I replace just the attention weights. I will also check what happens to its probability among all tokens.

**Hypothesis.** A rewrite recovers more correct state choices when it borrows the final token's attention weights from a familiar wording for the same place than when it borrows those weights for a different place.

Two sketches of the headline comparison follow. The numbers are invented. Each block represents roughly two points of accuracy.

```text
Supports a place-specific rescue        Rejects a place-specific rescue
Unchanged    ████                    7%  Unchanged    ████          7%
Other place  ██████                 12%  Other place  ██████       12%
Same place   ██████████████████████ 45%  Same place   ██████       12%
```

Both donors improving by the same amount would be evidence that the pattern can be reused across places. The possibility that neither donor helps also matters.

### Protocol · 15:04 PT

I will use the 128 places and all five final varied-wording checkpoints, training seeds 11, 22, 33, 44 and 55. I keep the original seeds because the object is the previously observed behavior. Each model has four decoder blocks, width 256, four query heads and two key/value heads, with 3,737,856 parameters. The tokenizer has 3,072 entries, including 50 single-token state names. The frozen checkpoints come from step 3,584, after 444 mentions per place. I selected this high-exposure regime after the earlier study. There is no random sample of donors. I will enumerate every other place with the same name length in tokens and a different true state, score each patch separately and average within recipient. An average of attention maps would answer a different question.

For the main intervention I will take the softmax attention row at the final “in” from “X is located in” and substitute it for the row at the final “in” of “X can be found in”, in every block and head at inference. Each head still reads values computed on the recipient run. Earlier layer interventions can change later recipient values. The two prompts have four tokens after the name and no answer. I will use exact lengths, no interpolation, and never copy keys, values or token embeddings in this intervention.

I will compare unmodified rewrite, other-place patch and same-place patch on all eligible recipients, including original successes and donor misses. The trained prompt supplies a reference. The main score is best-of-50 accuracy. For each contrast I will average over places per seed and form a paired 95% Student interval over the five seed differences (4 degrees of freedom). These intervals describe training variation conditional on this panel. I will display all five seed results. I will call five percentage points a material effect, about six additional correct places per model. Support for material place-specific rescue requires the lower bounds for same minus other and same minus unchanged to exceed five points. An upper bound below five for either rejects that material claim. Otherwise I will call it unresolved. I will report a shared benefit separately if both patches clear that threshold against unchanged. Small differences can still matter, so I will give the estimates even if the claim fails.

I will also record full-vocabulary top choice and log probability of the correct state, plus the accuracy of each intervention where the trained wording originally succeeds and the rewrite fails. In that subset I will also restrict other donors to successful trained prompts and report coverage. Direction reversed, one layer at a time, and all query positions instead of only the final one will be descriptive checks. None replaces the main test. I will recompute all baselines in the same session. I will store place-level outcomes and aggregates as CSV files, discarding attention matrices after scoring.

**Stop rules.** I will stop this study if the prompts cannot be aligned, fewer than 115 places have a valid other donor, or any seed has fewer than 50 trained-correct rewrite-wrong cases with an eligible correct other donor. I will require a native gap of at least 30 points on each seed. I will stop to repair any disagreement in top choices between explicit attention and the original decoder or a self patch. As a positive implementation check only, replacing the entire attention output at the final token in all layers should reproduce the trained logits because both last-token embeddings are identical. I will require maximum logit error below 0.001 for these checks and finite scores throughout. If I cannot validate the implementation I will withhold the intervention result. I will not switch wordings, checkpoints or layers to rescue the hypothesis.

### 15:06 PT · Plan locked

After reviewing the two mock figures I retained both contrasts. I fixed the plan above before running any of the experiment scripts. The initial donor test uses all other places at the matched length with a different state. I will use the subset with correct donors to check for a difference in donor quality.
