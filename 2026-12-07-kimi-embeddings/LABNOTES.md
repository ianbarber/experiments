# Lab notebook, 7 December 2026

## Before scoring

The question is whether a permanent shift of LFM3-1.7B-Base's token embeddings toward Kimi-K3.1-Pro's can improve LFM when deployed alone. I located the BF16 input table in Kimi shard 94. The static-table experiment fits on a single RTX 3090. Predicting contextual Kimi features from LFM would be a separate intervention.

I will match ordinary tokens by exact bytes and use a four-fold token split. For each fold I will predict its LFM vectors from Kimi vectors using a centered ridge map estimated only on the other folds. I will normalize each projected target to the original LFM row norm, blend it into the original at 25%, and restore that norm. I will compare this with native LFM and a control using shuffled target directions at exactly the same per-token angles. The output head will use its original weights throughout. Secondary blends of 10% and 50% check dose sensitivity. I will fix the ridge coefficient at 0.1 times the average diagonal of the centered feature Gram matrix.

I will use all ARC-Challenge test questions as the primary benchmark and ARC-Easy test questions as a related check. No ARC examples or labels enter the fit. I will use a fixed zero-shot multiple-choice prompt and select the highest next-token logit for the offered letters. I will report paired changes, flips and uncertainty. My prediction is little average change at 10–25% and some loss at 50%. A consistent gain on both sets or a matched shuffle doing just as well as aligned embeddings would be worth investigating. These are predictions without a pass threshold.

## After scoring ARC, before follow-up

At 25%, ARC-Challenge fell by 39/1,172 and Easy rose by 5/2,376, while the shuffled control gained 2 and 9. At 10% both splits gained about two points. At 50% both deteriorated. I also counted predicted letters. On Challenge, A selections went from 233 to 286 at 10% and 339 at 25%. Task formatting could account for part of the apparent gain.

I am freezing the 10% dose and the original map for a follow-up. I will compare it with the same angle-matched shuffled control at 10%, extend the same fixed prompt to every labeled CommonsenseQA validation example, and decompose the aligned shift into two runs. One will edit only the token types used to write the question/answer scaffold and option markers (even if they occur elsewhere), and one will edit all the other shared token types. I selected CommonsenseQA after seeing ARC, before evaluating any CommonsenseQA item. These checks should help distinguish lexical transfer from a formatting response. The two ablations need not add linearly.

## Before reading follow-up outcomes

To check transfer beyond the multiple-choice interface, I will also score ordinary next-token prediction on WikiText-2 raw test articles. I will take one seeded random contiguous block of 256 tokens per article with at least that many tokens, reset context at the block start, and score the remaining 255 tokens with the full native output head. I will compare native, aligned 10% and shuffled 10% on exactly the same blocks. This is an additional exploratory endpoint.

## Follow-up results

I replayed native and 10% aligned ARC with identical predictions and gold-choice log probabilities on every item. The matched 10% shuffle beat the aligned map numerically on all three benchmarks. Editing only ten format token types matched or exceeded the all-row accuracy on Challenge and CommonsenseQA, and was within one question on Easy. Editing their complement scored below baseline on all three. This supports a question-format effect and makes the all-row score increase weak evidence for transferring teacher-specific knowledge.

The prose check yielded perplexities of 21.09 native, 20.70 aligned and 20.48 shuffled. There were 61 eligible articles and 15,555 predictions. The paired article interval for the aligned loss change crossed zero. I am recording the full dose sweep, ablations and per-question outcomes together, including the original primary dose.

## Donor attribution, before new scoring

The previous shuffle borrowed both its direction distribution and each token's displacement size from Kimi. I will keep the ten token types, original prompt and secondary 10% blend fixed. The primary comparison will be the matching Kimi direction against the mean of five isotropic random directions at exactly the same per-token angles on ARC-Challenge. I will also evaluate ARC-Easy, CommonsenseQA and all 500 OpenBookQA main test items. OpenBookQA is fresh to this experimental series and uses the same letter-choice interface.

If Kimi supplies useful token directions, a sketch in hypothetical accuracy points is Kimi +3, random +0, reverse −2. If the particular direction is dispensable, a plausible sketch is Kimi +2, random +2, reverse variable. My prediction is that the Kimi edit will beat at least some isotropic edits, but structured edits made entirely from LFM may also help. I will report paired differences and question-bootstrap intervals conditional on five fixed seeds (42–46), plus individual seed results. No threshold will select an edit.

I will separate direction from size by testing the true Kimi direction with the original, permuted and constant angles, and the same random directions with original and constant angles. A 0.10-radian constant is fixed independently of inspecting the ten measured angles. Additional controls are an angle-matched reversed Kimi direction, LFM's own vocabulary mean at the constant angle, and the radial component alone. I will compare Kimi-K3.1-Pro and Qwen3.5-2B-Base on identical three-way vocabulary anchors and equal angles. The second teacher comparison reuses LFM's evaluation and changes only the donor for the ridge fit. Every benchmark uses the native output head. I will verify that the ten-row Kimi edit replays the earlier decisions before interpreting the controls. If it fails to reproduce, I will diagnose the discrepancy first.

The replay reproduced every previously recorded native and ten-row Kimi decision. On the fresh OpenBookQA set, native answered 293/500 correctly and the Kimi edit answered 328/500. Reversing the ten Kimi directions gave 132/500. The size of that drop surprised me. On CommonsenseQA the reverse edit chose the first option on 681/1,221 questions, versus 204 for native LFM. I will check whether the gain persists when every possible correct-letter position is equally represented on the same OpenBookQA questions.

For the position check, I will rotate the four OpenBookQA options through all four positions for every question. I will average accuracy across its four versions before bootstrapping whole questions. I will compare native LFM, Kimi, reversed Kimi, the donor-free LFM vocabulary mean, the five angle-matched random directions and both vocabulary-matched donors. Rotation balances the correct letter while preserving each question and answer set. A gain there would rule out a simple advantage from the original answer-letter frequencies, though the model may still be more responsive to the multiple-choice format.

The donor-free rotation toward the mean of LFM's own ordinary token vectors reached 840/1,172 on ARC-Challenge and 324/500 on OpenBookQA, close to Kimi's 839 and 328. Sufficiency of that LFM direction does not establish that Kimi actually used it. I will decompose each Kimi tangent vector into its projection on the LFM-mean direction and the remaining perpendicular component. I will apply each component separately at its natural size and compare with the intact Kimi edit, a pure LFM-mean direction at the original Kimi angles and the reverse of the entirely donor-free mean edit. This is an exploratory mechanism check. Component effects on accuracy need not add.

One of the first four random directions produced almost the full gain while another reduced accuracy. To describe seed variation, I will score 32 prespecified Gaussian seeds (42–73, including the original five) on OpenBookQA at the original angles. I will count how many reach the matching Kimi score. The question-bootstrap intervals for the original five seeds remain conditional on those seeds. I will stop after this seed check, the mean-direction decomposition and the already planned rotation check.

## Attribution outcome

The 10% Kimi edit beat the mean of five independent matched-size random directions by 3.00 points on ARC-Challenge (paired 95% question interval +1.30 to +4.66). Fixing Kimi and Qwen to the same anchors and angle gave 835 and 840 correct respectively, and both gave 326/500 on OpenBookQA. Positive steps toward LFM’s own mean at a constant angle gave 840/1,172 on Challenge. The orientation was consequential, with no consistent advantage for Kimi over these structured alternatives.

The signed Kimi component along LFM’s mean axis accounted for 3.90% of the sum of squared angular steps, but alone scored 72.27% on Challenge, versus 71.59% intact and 69.62% perpendicular-only. The projected component also retained most or all of the improvement on the other three sets. Eight tokens had negative signed projections and two had positive projections. A positive move toward the mean for every token is a separate sufficient intervention. The behavioral effects of components need not add.

Rotating the four OpenBookQA options through every position retained the gain. Native scored 58.95%, Kimi 64.05%, and the donor-free LFM mean 64.35%. The original imbalance in correct answer letters cannot explain this pattern by itself.

The extended random-seed worker was interrupted before writing its per-question table. I reran the same frozen 32-seed specification and checked the first five against the saved main-run decisions.

The complete 32-seed OpenBookQA random panel ranged from 219 to 324 correct (mean 287.4). No random edit reached Kimi’s 328 correct. I stopped as planned. This supports a direction effect, with a similarly effective direction available from LFM itself.
