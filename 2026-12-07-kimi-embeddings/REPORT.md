# Can Kimi’s token embeddings improve LFM?

A small edit raised LFM’s accuracy on three multiple-choice benchmarks. Editing just ten token types used to format the questions reproduced the gains, and shuffling the Kimi targets produced slightly higher scores on all three. This experiment shows how much an apparent model upgrade can depend on how the model reads a question.

## Experiment

I extracted Kimi-K3.1-Pro’s 2.35 GB input embedding table and matched 56,613 ordinary LFM3-1.7B-Base tokens to Kimi tokens with exactly the same bytes. These matched rows covered 99% of token occurrences in the ARC prompts. I learned a linear map from Kimi’s 7,168 coordinates to LFM’s 2,048 on three quarters of the matched tokens, used it to predict LFM-space vectors for the remaining quarter, and rotated the folds until every prediction was out of sample. The mean cosine with LFM’s native vector was 0.495, versus 0.070 for a mismatched target. [Kimi weights](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) · [LFM weights](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)

I moved each LFM input row partway toward its mapped Kimi target and restored its original norm. LFM normally ties its input and output tables, so I passed the edited input vectors directly to the model and scored with its original output head. Every question was answered by LFM alone. Alignment used vocabulary rows and zero benchmark questions. These are zero-shot, next-answer-letter scores under one fixed prompt. [ARC](https://huggingface.co/datasets/allenai/ai2_arc) · [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa)

## Results

The dose specified for the primary analysis was 25%. ARC-Challenge fell from 814/1,172 to 775/1,172, a difference of −3.33 percentage points (paired 95% interval −5.72 to −0.94). ARC-Easy gained 5/2,376 (+0.21 points, −1.01 to +1.39). At 50%, accuracy fell by 12.63 and 7.91 points, respectively.

The secondary 10% dose gained 24 correct ARC-Challenge answers and 48 correct ARC-Easy answers. I fixed that dose, then added a shuffle at the same dose, two ablations and a new question set. All conditions below use the same examples and scoring within each column.

| Input embedding change | ARC-Challenge (1,172) | ARC-Easy (2,376) | CommonsenseQA validation (1,221) |
| --- | ---: | ---: | ---: |
| Native LFM | 69.45% | 84.39% | 49.88% |
| 10% toward matching Kimi token | 71.50% | 86.41% | 55.45% |
| 10% toward shuffled targets, matched angle | 72.78% | 86.57% | 56.76% |
| 10% toward matching Kimi token, ten format token types only | 71.59% | 86.36% | 55.86% |
| 10% toward matching Kimi token, all other shared types only | 67.83% | 83.38% | 49.14% |

The format token types were `Question`, `Answer`, the letters A–E, colon, period and newline. The edit applies wherever those ten types occur, including punctuation in the question body. The remaining 56,603 matched types alone produced lower point estimates on all three sets. The shuffled control used a different token’s target direction and preserved each row’s angular displacement and norm before BF16 rounding. It retained the Kimi-derived displacement sizes. The aligned-minus-shuffled differences were −1.28 points on Challenge (95% interval −2.47 to −0.17), −0.17 on Easy (−0.76 to +0.42), and −1.31 on CommonsenseQA (−2.95 to +0.33).

On a separate open-vocabulary check, I scored 15,555 next tokens across 61 WikiText-2 raw test articles. Native LFM had perplexity 21.09, aligned 10% had 20.70, and shuffled 10% had 20.48. Lower is better. The aligned change in mean negative log likelihood was −0.019 nats per token (paired article-bootstrap 95% interval −0.066 to +0.008). This small sample leaves the prose effect uncertain. [WikiText](https://huggingface.co/datasets/Salesforce/wikitext)

## Interpretation

The static tables share structure. Accurate token-to-token correspondence contributed no observable advantage to these gains over one angle-matched shuffle. The ten-token result makes sensitivity to question formatting a concrete explanation. Every multiple-choice set used the same answer-letter format, and the two ARC splits are related. The 10% control, ablations, CommonsenseQA and prose checks were added after seeing ARC. Intervals are unadjusted, conditional on this map and shuffle seed.

[Lab notebook](LABNOTES.md) · [Reproduction instructions](code/README.md) · [Primary estimates](results/summary.json) · [Follow-up estimates](results/followup/summary.json) · [Prose check](results/followup/prose.json)
