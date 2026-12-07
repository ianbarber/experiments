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
