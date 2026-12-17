# How much factual recall can attention weights restore?

## A familiar fact with a different verb

Take two prompts about the same place.

- Familiar during training — “Seattle is located in”
- Withheld from training — “Seattle can be found in”

The second prompt changes the verb while keeping the name, the last token and the distance to the answer fixed. Across 128 places, five small models put the right state first among 50 choices **81.1%** of the time on the familiar wording and **7.3%** on the rewrite. The question is whether the way the final token reads the preceding tokens accounts for some of that gap.

The idea comes from [Zucchet et al., Figure 3](https://arxiv.org/pdf/2503.21676v2#page=5). They replaced a model's attention patterns during training with patterns from a reference checkpoint and studied the learning plateau. Here I intervene **at inference**, within one frozen model, across wordings. This tests whether borrowing an attention pattern can help retrieve an already practiced answer. It cannot establish when the relevant circuitry formed.

## What moved

For every block and head, I saved the attention probabilities at the final “in” of the familiar prompt. This row assigns weights to positions up to and including that token. I ran the rewrite and substituted the saved row just after the causal softmax. Each head multiplied it by the rewrite's own value vectors. Earlier edits can affect the final token's values in later blocks. The other token positions follow the original rewrite computation. The model sees no answer in either prompt.

I compared three runs on each recipient.

1. **Unchanged.** Let the rewrite compute its own attention.
2. **Other place.** Supply the familiar wording's weights for a different place with exactly as many name tokens and a different true state. Run each eligible donor separately and average the scores for that recipient.
3. **Same place.** Supply the familiar wording's weights for the recipient place.

The first comparison asks how much a familiar pattern can help even when it comes from somewhere else. The second asks how much more it helps to match the place. Both were specified in the [lab notes](LABNOTES.md) before measuring the intervention.

## The result

![Three attention conditions on 128 places in each of five models, with the same-minus-other advantage in each model.](images/rescue.png)

Each thin line joins results for one training seed on the same 128 places. All five models benefit from both edits. The right panel shows the additional gain for matching the place, in percentage points.

| Prompt and intervention | Best of 50 states, mean [95% interval] | Full vocabulary | Mean log probability of true state, nats |
|---|---:|---:|---:|
| Familiar prompt | 81.1% [70.4, 91.8] | 75.6% | −1.13 |
| Rewrite unchanged | 7.3% [2.7, 12.0] | 0.0% | −9.77 |
| Rewrite with other place | 26.7% [19.2, 34.2] | 0.4% | −7.73 |
| Rewrite with same place | 40.8% [29.1, 52.5] | 2.3% | −6.77 |

**Two effects coexist.** An unrelated place with a matching token count supplied a useful pattern. That gain was **19.4 points** over the unchanged rewrite [8.9, 29.9]. Matching the place added **14.1 points** [9.7, 18.5]. The total same-place gain was **33.4 points** [19.1, 47.8]. Both lower bounds required for a material same-place rescue exceeded the prespecified five points.

**The model still usually wanted to say something else.** The matching edit raised the correct token's mean log probability by 3.00 nats [2.01, 3.99] over the unmodified rewrite and 0.96 [0.74, 1.18] over other-place donors. Yet the correct state won the unrestricted next-token competition only 15 times in 640 cases. The intervention changed which state was preferred much more often than it produced a state as the actual completion.

## How many individual failures changed?

The main comparison includes places where the familiar wording itself failed. Restricting to the **472** cases where the familiar wording chose the correct state and the rewrite missed it, the same-place edit recovered **204** answers. In the full panel it also fixed 16 cases that both wordings missed and broke six previously correct rewrites. The resulting net change was 214 correct choices across 640 model–place cases.

A donor that can answer its own prompt might simply supply better attention. For 470 of those 472 misses, at least one eligible other donor also got its own state right. Keeping only those successful donors on both sides, the same-place rescue rate averaged **42.9%** across seeds and the other-place rate **26.6%**. The paired gain was **16.3 points** [11.6, 21.1]. This restriction selects different cases per seed. The all-place comparison remains primary.

## Direction and layers

Reversing the intervention supplied the rewrite's rows to the familiar prompt for the same place. Its best-of-50 accuracy fell from 81.1% to 19.2%, a change of −61.9 points [−74.5, −49.2]. The choice of attention pattern matters in both directions.

| Same-place edit on the rewrite | Accuracy among 50 | Change from unchanged, points [95% interval] |
|---|---:|---:|
| Layer 1 alone | 9.2% | +1.9 [0.8, 3.0] |
| Layer 2 alone | 9.8% | +2.5 [−4.0, 9.0] |
| Layer 3 alone | 15.6% | +8.3 [−4.2, 20.7] |
| Layer 4 alone | 23.1% | +15.8 [0.6, 30.9] |
| Final token, all layers | 40.8% | +33.4 [19.1, 47.8] |
| All token positions, all layers | 40.8% | +33.4 [12.0, 54.8] |

The last layer had the largest single-layer mean. These are descriptive comparisons with wide intervals. The two all-layer edits produced the same total, but disagreed about which answers were correct on 78 cases. Equal aggregate scores do not establish interchangeable mechanisms.

## Models, sample and uncertainty

I used five 3.74M-parameter causal decoders with four layers, width 256, four query heads, two key/value heads, rotary positions and tied embeddings. They trained from scratch on [SmolLM FineWeb-Edu-Dedup](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus#fineweb-edu-deduplicated) with synthetic sentences about 128 US places across 36 states. The labels were checked against the [2024 Census places gazetteer](https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/). Each place occurred 111 times in each of four forms. All state names were single tokens. “X can be found in” was withheld for every place. I chose this pair and the final checkpoints after seeing the original unpatched scores. The prompt pair was particularly favorable for finding a rescue.

I evaluated the same 128 places per seed. Each place had 1–37 eligible other donors, giving 3,480 ordered pairs per model. Each recipient has equal weight within a model. Each model has equal weight in the mean. Intervals are two-sided 95% Student intervals on the five seed estimates or within-seed differences, with four degrees of freedom. They quantify training variation on this fixed panel. They do not capture uncertainty over other prompts, populations or relations. The [estimates](results/summary.csv) include individual seeds and all endpoints.

## Verdict

Borrowed attention weights were sufficient to restore part of the ranking on this specific rewrite. A useful component transferred even across places. Matching the place helped further. This extra gain could reflect name-specific token alignment, information in the weights themselves, or better compatibility with the recipient's hidden states. A wrong-state donor changes both place and answer, so the test cannot separate those possibilities. It cannot locate the fact in a particular layer or establish flexible recall across relations. The low unrestricted accuracy is a practical limit on what “rescue” means here.
