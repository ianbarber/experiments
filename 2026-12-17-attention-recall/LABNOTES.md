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

### 15:07 PT · Input reconstruction

I rebuilt the panel from the cached, checksummed public source bytes. I recovered the same 128 places in order, the original 16,384 background crops and the same tokenizer and answer fingerprints. Eight small CPU tests passed. A deliberate empty-pool test initially produced a warning before raising the expected error. I moved that check before the mean and reran with warnings treated as errors. I can proceed to the five-model eligibility check.

### 15:07 PT · Eligibility check

I found 128 eligible places and 3,480 ordered other-place pairs per seed. In seed order the familiar prompt got 108, 114, 97, 112 and 88 states right, the rewrite 11, 3, 16, 7 and 10. All gaps exceed 30 points. Of 472 discordant cases, 470 have an eligible correct other donor, with 78 or more per seed. Native top choices match the explicit implementation. The largest logit discrepancy is below 0.000023. The two plumbing checks have zero maximum error. The fixed pair clears the gates, so I will run the planned comparisons.

### 15:07 PT · Frozen intervention

I measured 7.34% unchanged, 26.72% with other places and 40.78% with the same place. Both planned differences for same-place attention clear the threshold. Same minus other was +14.06 points [9.67, 18.45] and same minus unchanged was +33.44 [19.12, 47.75]. The result resembles the confirming sketch. The other-place improvement of 19.37 points [8.86, 29.89] was larger than I sketched. I interpret this as evidence for both reusable and place-sensitive routing. It does not establish what information the weights encode.

In the 470 matched misses with successful donors on both sides, same minus other was +16.34 points [11.58, 21.10]. Reversing the swap took the familiar wording from 81.09% to 19.22%. Layer 4 had the largest single-layer mean. I will keep those tests descriptive, stop the intervention sweep and verify that the standalone training and analysis paths reproduce the measurements.

### 15:08 PT · Reproduction check

I packaged the varied schedule alone and retrained seed 11 from the rebuilt inputs. Every weight and buffer matched the saved model exactly. I will use the same standalone path to check the remaining four models. These are reruns of the original seeds, so the sample size stays five.

### 15:11 PT · Closeout

All five newly trained models matched the saved parameters and buffers exactly on the same hardware. Replaying the interventions on the rebuilt models gave the same per-place CSV. I regenerated the figure and summary from that CSV alone. This checks the packaging, with no additional evidence from new seeds.

I checked the unrestricted output separately. Across 640 cases the unchanged rewrite never put the state first over all tokens. The matching patch did so 15 times. Its largest benefit was choosing among states. I will report that distinction alongside the headline, with the real paired gains in the figure and the hypothetical comparison only in these notes. The evidence supports a partial restoration of recall for these prompts. I am closing the study here.
