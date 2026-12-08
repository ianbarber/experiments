# Did Kimi’s token representations supply the multiple-choice gain?

A model can share structure with another model without gaining a new capability from it. Kimi’s input table offered a way to test both claims. Its token vectors predicted part of LFM’s token vectors on held-out vocabulary, and a small edit toward those predictions improved LFM’s multiple-choice scores. The controls below ask what information that edit actually required.

## What the tables shared

I matched 56,613 ordinary Kimi-K3.1-Pro and LFM3-1.7B-Base tokens by exact bytes. These included 99% of token occurrences in the ARC prompts. In four vocabulary folds, I fitted a centered ridge map from Kimi’s 7,168 coordinates to LFM’s 2,048 on three folds and predicted vectors for the fourth. The mean cosine with LFM’s own held-out vector was **0.495**, versus **0.070** for mismatched targets. This measures recoverable structure in these two static tables. Whether it represents anything useful for answering a question requires a behavioral test. [Kimi weights](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) · [LFM weights](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)

I blended each native input row toward its mapped Kimi target and restored its original norm. LFM’s output weights stayed native despite its normally tied input and output tables. LFM answered alone. Zero benchmark questions entered the map fit, and the initial benchmarks used a fixed answer-letter interface. [ARC](https://huggingface.co/datasets/allenai/ai2_arc) · [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa)

## Where the original gain came from

The primary 25% blend reduced ARC-Challenge from 814 to 775 correct out of 1,172 (−3.33 points, paired 95% interval −5.72 to −0.94). On ARC-Easy it gained 5/2,376 (+0.21, −1.01 to +1.39). A 50% blend reduced accuracy by 12.63 and 7.91 points, respectively. The secondary 10% blend improved both sets and prompted the token-type ablations and CommonsenseQA check.

| Input table | ARC-Challenge | ARC-Easy | CommonsenseQA |
| --- | ---: | ---: | ---: |
| Native LFM | 69.45% | 84.39% | 49.88% |
| 10% blend, all 56,613 shared tokens | 71.50% | 86.41% | 55.45% |
| 10% blend, matched-angle shuffled targets | 72.78% | 86.57% | 56.76% |
| 10% blend, only ten format token types | 71.59% | 86.36% | 55.86% |
| 10% blend, other 56,603 types only | 67.83% | 83.38% | 49.14% |

I chose the ten types *after* seeing the broad edit’s gain, by tokenizing the prompt scaffold. They were `Question`, `Answer`, A–E, colon, period and newline. Editing a type affects every occurrence, including punctuation in a question body. This ablation found one sufficient group. The original shuffle used directions from the fitted donor map and retained Kimi’s per-token step sizes. On ordinary prose, native, aligned and shuffled perplexities were 21.09, 20.70 and 20.48 across 15,555 next tokens. The aligned change in mean negative log likelihood was −0.019 nats per token (95% interval −0.066 to +0.008). [Token ablations](results/followup/summary.json) · [WikiText check](results/followup/prose.json)

![Original ablation comparing all rows, the ten format rows and their complement.](images/format.png)

### Which of the ten token types were sufficient?

I split the original ten-row Kimi edit into two disjoint groups and replayed all four combinations. Editing just the input rows for `Question` and `Answer` reproduced the gain across four benchmarks. The remaining eight types were A–E, colon, period and newline.

| Accuracy change from native, points | ARC-Challenge | ARC-Easy | CommonsenseQA | OpenBookQA |
| --- | ---: | ---: | ---: | ---: |
| `Question` and `Answer` | +2.90 | +2.27 | +6.63 | +7.00 |
| Other eight types | −0.43 | −0.21 | −0.57 | −1.00 |
| All ten | +2.13 | +1.98 | +5.98 | +7.00 |

On ARC-Challenge the two-word gain had a paired 95% interval of +1.02 to +4.78 points. On OpenBookQA it was +3.60 to +10.40. Every interval for the eight alone included zero. The two sufficed as a group; a separate ablation would be needed to apportion the effect between the two words. This narrows the earlier ten-type finding on this exact prompt. Other token sets can also produce a gain. [Factorial estimates and interactions](results/attribution/format_groups.json) · [Per-question choices](results/attribution/format_groups.csv)

## Did the ten edits need Kimi?

I kept the ten rows and scoring fixed. The original edit rotates the rows by 0.065–0.091 radians. At those exact angles I tried five unrelated directions drawn uniformly in the tangent plane, the opposite of each Kimi direction, and permutations of the step sizes across tokens. I also tested a control constructed wholly from LFM: rotate each row by 0.10 radians toward the mean of LFM’s normalized ordinary vocabulary vectors. The angle was fixed before inspecting the ten measured values. For a second-donor comparison I fitted Kimi and Qwen3.5-2B-Base on the same 52,183 three-way vocabulary pairs and used the same fixed angle for both. OpenBookQA was new to this series. [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B-Base)

| Ten-row edit | ARC-Challenge (1,172) | ARC-Easy (2,376) | CommonsenseQA (1,221) | OpenBookQA (500) |
| --- | ---: | ---: | ---: | ---: |
| Native LFM | 69.45% | 84.39% | 49.88% | 58.60% |
| Mapped Kimi, original angles | 71.59% | 86.36% | 55.86% | 65.60% |
| Five random directions, same angles¹ | 68.58% | 83.73% | 49.81% | 58.56% |
| Reverse Kimi, same angles | 37.03% | 47.73% | 21.46% | 26.40% |
| LFM’s vocabulary mean alone, fixed angle | 71.67% | 85.73% | 55.94% | 64.80% |
| Kimi, shared fit and fixed angle | 71.25% | 86.32% | 54.63% | 65.20% |
| Qwen, shared fit and fixed angle | 71.67% | 86.62% | 55.86% | 65.20% |

¹ Each seed independently draws a direction for each of the ten tokens. The row reports the mean accuracy across five edits to LFM. The correctly mapped Kimi edit beat that mean by **3.00 points** on the primary ARC-Challenge comparison (paired 95% interval **+1.30 to +4.66**) and **7.04 points** on OpenBookQA (+4.00 to +10.08). Intervals resample questions while keeping the chosen seeds together. They quantify variation over test items, conditional on those seeds.

The per-token assignment of step sizes had a smaller effect. Kimi with the original sizes differed from the five permutations by −0.12 points on ARC-Challenge (−0.58 to +0.29), +0.06 on ARC-Easy, +0.23 on CommonsenseQA and +0.92 on OpenBookQA (+0.04 to +1.92). Applying only the small radial attenuation implicit in each rotation changed accuracy by at most half a point on all four sets. At equal angles the matched Kimi–Qwen difference on ARC-Challenge was −0.43 points (−1.37 to +0.43), and on OpenBookQA the two got the same number correct. [Design and angles](results/attribution/design.json) · [Paired estimates](results/attribution/summary.json)

Because direction seeds varied substantially, I extended the OpenBookQA random comparison to 32 seeds (27 additional). The random edits ranged from 219 to 324 correct out of 500, with a mean of 287.4. **None of 32 reached Kimi’s 328.** This comparison gives Kimi credit for finding a useful orientation, while the LFM-only and second-donor controls test whether finding one required Kimi. [Seed-level choices](results/attribution/openbook_random.csv)

## Which part of the Kimi edit carried the gain?

A donor-free edit can work for different reasons than Kimi's. To test the actual Kimi edit, I split each of its ten rotations into two components at the original LFM vector. One lies along the axis pointing toward LFM’s vocabulary mean. The other is perpendicular to that axis. I applied each component at its natural signed angular size. Eight of the ten projections point *away* from the mean, while the projections for `Question` and `Answer` point toward it. The sign and size of the projection depend on the token.

| Ten-row edit | ARC-Challenge | ARC-Easy | CommonsenseQA | OpenBookQA |
| --- | ---: | ---: | ---: | ---: |
| Native LFM | 69.45% | 84.39% | 49.88% | 58.60% |
| Full Kimi rotation | 71.59% | 86.36% | 55.86% | 65.60% |
| Kimi component on the LFM-mean axis | 72.27% | 86.70% | 56.59% | 64.80% |
| Remaining perpendicular component | 69.62% | 84.68% | 49.96% | 60.40% |

Only **3.90% of the summed squared angular displacement** across the ten rows lay on the LFM-mean axes, before BF16 rounding. That small component alone reproduced most or all of the gain. Keeping the much larger perpendicular component gave scores near baseline on the first three sets and a smaller gain on OpenBookQA. There the full edit exceeded the perpendicular component by 5.20 points (paired 95% interval +2.00 to +8.60). The network is nonlinear, so the component scores cannot be added to allocate a percentage of accuracy to each direction. This decomposition was added after the donor-free mean edit proved effective. [Per-token projections](results/attribution/mean_projection.json) · [Paired estimates](results/attribution/summary.json)

![Accuracy changes from the complete Kimi edit, its two components and donor-free controls.](images/attribution.png)

Points show differences from the same native LFM baseline. Bars are paired 95% question-bootstrap intervals. The random condition averages the five fixed direction seeds. The LFM-mean edit uses a fixed 0.10 radians and can be constructed from LFM alone.

## Did the effect survive balancing the correct answer letter?

I rotated each OpenBookQA question’s four choices through all four positions. Every question then had the correct answer under A, B, C and D exactly once. Across 2,000 presentations, native LFM scored **58.95%**, mapped Kimi scored **64.05%**, and the donor-free LFM mean scored **64.35%**. The gains were +5.10 points for Kimi (95% interval +3.05 to +7.20) and +5.40 for the LFM mean (+3.10 to +7.75), resampling the 500 whole questions. This rules out the original correct-letter frequencies as a sufficient explanation. Every presentation still used the same multiple-choice interface. [Option-order results](results/attribution/option_order.json)

## Can we identify useful tokens before scoring a task?

I froze the broad 10% edit and tested two tasks without an answer-letter prompt. For LAMBADA, LFM predicted a story’s final word over its full vocabulary. I kept English passages whose last word is one LFM token and whose prefix is at most 256 tokens. For BLiMP, LFM chose between grammatical and ungrammatical continuations at the one token where a sentence pair differed. I sampled four subject–verb agreement paradigms equally. ARC-Challenge served as a previously inspected positive control. [LAMBADA data](https://huggingface.co/datasets/EleutherAI/lambada_openai) · [BLiMP paper](https://aclanthology.org/2020.tacl-1.25/) · [BLiMP data](https://huggingface.co/datasets/nyu-mll/blimp)

For each task, I used 256 separate calibration examples to estimate which of the existing edits would raise the correct answer’s log probability. At every occurrence of a token, I took the gradient with respect to its input embedding and measured how far the actual Kimi edit pointed along that gradient. I summed these estimates by token type and locked up to ten positive-scoring types seen in at least five examples. The test then measured what happened when I actually edited those rows. [Locked tokens and scores](results/discovery/selections.json) · [Calibration and evaluation splits](results/discovery/manifest.csv)

| Evaluation | Native | All 56,613 | All minus native, points (paired 95% interval) | Selected rows only | All except selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge (1,172) | 69.54% | 71.59% | +2.05 (+0.17 to +4.01) | 72.35% | 67.83% |
| LAMBADA final word (1,024) | 46.88% | 46.39% | −0.49 (−1.66 to +0.68) | 46.88% | 46.00% |
| BLiMP agreement (640) | 88.59% | 87.81% | −0.78 (−1.88 to +0.16) | 88.75% | 87.81% |

On ARC, calibration recovered four of the original ten types, including `Question`, newline, `A` and period. The new ten alone gained **2.82 points** (+0.94 to +4.78). The ten most frequent eligible types gained 2.05 points. Using the same selected rows and angles with directions toward LFM’s own mean gave 73.04%. On the other tasks, the rule found plausible cues including `She` and ` said` for stories, and ` of` and ` who` for grammar. Editing the ten story rows yielded the same number of correct endings as baseline. Only seven grammar rows qualified, and editing them gained one correct answer. The intervals are pointwise and conditional on the calibration sets. Both native and broad ARC scored one more question correct in this replay, which used different batching and arithmetic for the final choice scores. All differences above use the baseline from this run. [Scores and paired intervals](results/discovery/summary.json)

The broad edit also showed no clear gain in correct-answer log probability on either new task. A different broad edit *did* help on story endings. Keeping Kimi’s step size for each token and rotating toward LFM’s own vocabulary mean yielded **49.12%**, up **2.25 points** (+0.78 to +3.71). A matched-angle shuffle gave 48.44%. Of its 23 net additional correct endings, 20 came from the 734 stories in which the exact target token appeared earlier and three from the other 290. This descriptive split was chosen afterward. The same mean-direction edit scored 86.09% on grammar. These results show that some vocabulary-wide edits improve story prediction and that the direction that helps depends on the task. [All control comparisons](results/discovery/summary.json) · [Story breakdown](results/discovery/story_checks.json)

## Does the edit move LFM toward a state it can reach with context?

For 1,023 story endings with a long enough unrelated opening available, I gave native LFM the whole story and saved the state at its last input token. I repeated this with an unrelated opening of the same token length leading into the *same final eight tokens*. Then I gave LFM just those eight tokens and measured whether the broad Kimi edit brought its state closer to the true story than to the unrelated one. This asks whether the edit recovers anything specific to the missing opening. The full-story state is one LFM can reach by construction. This comparison tests a specific consequence of adding context inside LFM. It cannot establish whether LFM ever reaches a corresponding state in Kimi.

At the final block the edit increased cosine similarity to the true-story state by **0.00326** and to the unrelated-story state by **0.00299**. The difference was **+0.00027** (paired 95% interval −0.00019 to +0.00073). All four sampled blocks showed this pattern. Native LFM predicted **480/1,023** endings with the true story and **2/1,023** with just the suffix. The edited suffix recovered the same two. It did raise the correct word’s mean log probability by 0.043 nats (+0.019 to +0.070), compared with 6.53 nats gained by supplying the true opening. The edit moved the short representation toward states produced by longer contexts, with little evidence that it recovered the particular context that supplied the answer. [State and answer estimates](results/discovery/summary.json)

## Interpretation

The Kimi map found a direction with a reproducible behavioral effect. Its benefit depended strongly on orientation, appeared with a second donor and could be reproduced from LFM’s own vocabulary. Even within the Kimi edit, a small signed component along an LFM-defined axis carried most of the benchmark gain. On ARC, two overlapping sets of ten edits proved sufficient. The broad edit’s gain did not carry over to the story and grammar samples. It gives little reason to attribute the gains to uniquely Kimi-derived knowledge. The choice of the ten tokens and the small dose followed the original ARC observations. The attribution controls test that particular intervention, and OpenBookQA extends it to another dataset under the same scoring format.

The replication and contextual study address different claims about shared representations. A mapped subject state could redirect another model’s recall. Deliberately increasing agreement between intermediate representations gave no clear additional free-response gain. [Plato’s Key replication](../2026-12-04-platos-key/REPORT.md) · [Contextual study](../2026-12-07-contextual-distillation/REPORT.md)
