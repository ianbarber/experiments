# Which models can use another model’s factual key?

## The experiment

I took the residual at the last token of a subject name in a donor, translated it with a centered Procrustes rotation and a single scale, and wrote it over the corresponding token of a different subject in a recipient. In both directions of the Mamba/Qwen comparison, inserting the donor state for macOS into “Google Keep, created by” made the recipient generate “Apple” (CounterFact donor case 10393 and recipient case 4305). Every weight stayed frozen.

The three small checkpoints all have width 2,048. LFM3-1.7B-Base mixes short convolutions and attention. Qwen3.5-2B-Base mixes gated delta and attention layers. Mamba-1.4B is a pure state-space language model. For Mamba I replaced a token in the residual stream passed to the next block and ran the downstream scan over the prompt. The experiment also includes Qwen3.8-27B as a larger post-trained donor in NF4 and LLaDA-8B-Base as a BF16 diffusion donor. [Checkpoint revisions](PLAN.md)

I used the true targets in CounterFact, reserved 20 subjects for a raw-output pilot, split the remaining normalized subject names into training, validation and test, and screened for independent greedy recall. A success needed the complete dataset label at the start of the completion, allowing case, whitespace and one leading article. Some prompts admit other valid continuations. For example, “Stiff Valentine was formed in” elicited a year, while the label was a city. This measure captures literal factual completion. Subject grouping can miss aliases. [CounterFact](https://rome.baulab.info/)

The stand-alone models recalled 3,403/21,850 (LFM), 3,143/21,847 (small Qwen) and 3,967/21,847 (Mamba). LFM/Qwen shared 2,311 facts and Mamba/Qwen shared 2,469. The two more expensive donors used the small hybrids’ shared pool. One landmark per training subject gave fewer than 2,048 independent centered directions. The primary map therefore used 256 training PCs in each model. I fit using paired facts, compared 16 layer pairs on validation and froze the best pair. Test swaps matched different subjects and answers under the same relation, preferring the same prompt template. No subject was reused within a test pairing. The second seed re-paired the same held-out pool.

## Functional transfer

| Donor → recipient | Test swaps | Donor/recipient blocks | Fitted | Shuffled | Self | Fitted − shuffled, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LFM3 → Qwen3.5 | 190 | 3 / 9 | 23.7% | 5.3% | 38.9% | +18.4 [13.2, 23.7] points |
| Qwen3.5 → LFM3 | 190 | 6 / 3 | 30.0% | 13.7% | 33.2% | +16.3 [10.0, 22.6] points |
| Mamba → Qwen3.5 | 204 | 24 / 6 | 30.4% | 6.4% | 36.8% | +24.0 [18.6, 29.4] points |
| Qwen3.5 → Mamba | 204 | 6 / 18 | 30.9% | 7.8% | 40.2% | +23.0 [17.6, 28.9] points |
| Qwen3.8 → LFM3 | 150 | 24 / 3 | 30.0% | 9.3% | 39.3% | +20.7 [14.7, 27.3] points |
| LLaDA → Qwen3.5 | 144 | 16 / 12 | 25.7% | 6.9% | 34.0% | +18.8 [13.2, 25.0] points |

![Held-out donor-answer rates across six directions.](images/transfer.png)

Each row uses identical test pairs in all three conditions. Error bars are 95% stratified bootstrap intervals on the first pairing. The last column above is the paired difference.

Holding the landmarks, test pairs and LFM recipient fixed, Qwen3.8 produced 45/150 donor answers and the smaller Qwen donor produced 46/150. The paired difference was −0.7 points (95% interval −7.3 to +6.0).

With Qwen3.5 as recipient, LLaDA produced 37/144 donor answers and LFM produced 36/144 on the matched comparison, a difference of +0.7 points (95% interval −6.2 to +7.6).

Qwen3.8 answered 1,867 of the 2,311 preselected native prompts. Its larger size, post-training and 4-bit precision vary together. The diffusion donor independently denoised a fixed eight-mask canvas. Its initial subject state was extracted before any answer position was filled. Removing every prompt token after the subject and refitting at the same layers yielded 38/144 versus 37/144 with the full donor prompt, and 36/144 versus 38/144 on the second pairing.

Self-swap uses the recipient’s own representation of the donor subject. The shuffled map preserves the training relation and permutes which recipient subject goes with each donor. Random rotations and validation-tuned shuffled maps are in the estimates table. Intervals resample disjoint test pairs within relation 10,000 times, conditional on the models, split and fitted map. The original post reported 41% median full-map accuracy and 55% median self-swap. Our fits, prompts, eligible populations and architectures differ. [Original experiment](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Estimates and intervals](results/estimates.csv) · [Relation counts](results/relations.csv)

## How much subject correspondence does fitting need?

I permuted training correspondences among different subjects sharing both the relation and correct answer. For example, one French-speaking person can be paired with another. I removed all singleton relation–answer groups and refit the exact, same-answer and same-relation maps on identical remaining landmarks. Every training subject in the same-answer condition received a different partner. The held-out pairs stayed fixed. All maps used layers selected on validation with exact subject correspondences.

| Direction | Training subjects | Exact pairs | Same answer, different subject | Shuffled within relation |
| --- | ---: | ---: | ---: | ---: |
| LFM3 → Qwen3.5 | 1228 | 49/190 | 39/190 | 14/190 |
| Qwen3.5 → LFM3 | 1228 | 61/190 | 52/190 | 24/190 |
| Mamba → Qwen3.5 | 1316 | 57/204 | 36/204 | 18/204 |
| Qwen3.5 → Mamba | 1316 | 59/204 | 49/204 | 14/204 |
| Qwen3.8 → LFM3 | 979 | 42/150 | 36/150 | 10/150 |
| LLaDA → Qwen3.5 | 966 | 35/144 | 28/144 | 11/144 |

All six directions retained an advantage over the relation-only shuffle with exact training-subject matches eliminated. On the first pairing the answer-preserving maps retained 46–81% of the exact maps’ gain over that shuffle. Exact matches added the most for Mamba → Qwen, 21/204 successes or +10.3 points (95% interval +6.4 to +14.7). This control still uses supervision from factual answers. Functional transfer on new subjects and the need for exact subject matches while fitting are distinct questions. [Paired estimates for both seeds](results/secondary.csv)

For the two small hybrid directions, full-width sensitivity tests used all 1,383 supported landmark directions plus a random orthogonal completion in the unseen subspace. The two completions gave 47 and 48 successes for LFM → Qwen and 63 and 66 for Qwen → LFM on the same 190 swaps. The 256-PC fits gave 45 and 57. At 16 PCs only 20 and 16 swaps worked. Compression preserved much of the full-width effect in these two comparisons. The data leave many equally good full-width fits to the training landmarks.

## What survives changing the question?

Only three naturally paired held-out CounterFact prompts, spanning two subject names, had the necessary pre-subject cue and jointly known answers to two relations. I therefore added a separate geography challenge. I removed country-name aliases from the training landmarks and refit at the frozen layers. Of 118 independent countries with one listed capital and language, both hybrids answered both questions for 80. I made 40 disjoint country pairs with different capitals and languages and used each pair for both recipient questions. [Country data](https://github.com/mledoze/countries/tree/5d15c0ff8c87ef2f1f8e944093522d4b2de2dd5b)

| Recipient question and donor cue | LFM → Qwen | Qwen → LFM |
| --- | ---: | ---: |
| Capital asked, language cue supplied | 9/40 (shuffled 0) | 14/40 (shuffled 0) |
| Language asked, capital cue supplied | 26/40 (shuffled 3) | 25/40 (shuffled 1) |

For one actual swap LFM saw “The official language of Italy is” and Qwen saw “The capital of Ethiopia is.” The fitted key produced **Rome**. Across both directions and both questions, no crossed completion began with the donor cue’s own answer. This is evidence that the recipient can use the transferred subject under another relation. Common country–language word forms can help with the language question. The two questions reuse the same countries. [Case outputs into Qwen](results/geography_lfm_to_qwen.json) · [Case outputs into LFM](results/geography_qwen_to_lfm.json)

## Where the final subject token fails

Product names often contain the answer to a manufacturer question. Replacing the last token of “Honda Passport” leaves “Honda” in the prompt. On trials where both subjects literally contained their respective answers before the final token, I moved the self-swap to the final token of the answer span, keeping the layer, prompts and subjects fixed.

| Recipient | Subject ending | Answer inside the subject |
| --- | ---: | ---: |
| Qwen3.5 | 4/50 | 34/50 |
| LFM3 | 3/50 | 27/50 |
| Mamba | 5/55 | 26/55 |

The second pairing reproduced the increase in all three recipients. This exploratory result helps explain low absolute self-swap accuracy. The intervention site depends on how the prompt presents the fact.

## Chaining and rescuing misses

With 1,205 common training subjects, the direct Mamba → Qwen rotation worked on 44/154 swaps and the Mamba → LFM → Qwen chain worked on 43/154, a paired difference of −0.6 points (95% interval −3.2 to +1.3). The second pairing gave 48/155 direct and 46/155 chained. The intermediate LFM block was selected on validation. Chaining came close to direct transfer on this one path. [Paired chain outcomes](results/chain.json)

For the rescue experiment, I started with donor-known test facts the recipient missed, required it to answer correctly after three in-context examples and checked that it still missed the original prompt. The fitted map recovered **22/137** verified Qwen misses versus **16/137** shuffled, and **37/115** LFM misses versus **33/115** shuffled. The paired differences were +4.4 points (95% interval −2.9 to +11.7) and +3.5 (−6.1 to +13.2). These intervals resample whole subjects, keeping together multiple facts about the same subject. A training-mean key alone recovered 19 and 13. A mapped wrong subject with a different answer from the same relation recovered 12/136 and 20/115. The models recovered some facts, but this study leaves the specific advantage over a relation-preserving shuffle uncertain. [Secondary estimates](results/secondary.csv)

### Does a larger donor import a fact, unlock it, or nudge recall?

Hazy recovered 267/1,463 dark memories (18%), with at most 1.1% for any control across their tested base models. Our earlier small-donor result left open whether the tougher shuffle or the donor explained the small paired advantage. I used the **post-trained Qwen3.8-27B in NF4 (4-bit)** as donor and LFM3-1.7B-Base as recipient. I kept the original 1,121 landmarks, blocks 24 → 3, 256 PCs, last subject token, and 16-token greedy prefix scorer. The global shuffle permutes landmark correspondences across relations. The Hazy post does not specify what its shuffle preserves. [Original rescue experiment](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Frozen design](results/rescue27/frozen_large.json) · [Predictions](PLAN.md#2026-12-08-extension-written-before-inference)

**Screen.** I ran the donor on all 21,919 canonical CounterFact prompts (21,906 distinct facts). It recalled 4,154 raw records, or 4,150 distinct facts. LFM missed 1,808 of those on a fresh bare-prompt replay. Requiring a usable last subject token in both models left 1,804. Excluding subject groups used as landmarks left 1,799, and excluding both subjects of every layer-selection swap left **1,796 facts from 1,784 subjects**. Of these, 361 belonged to the original test split. [Screening counts](results/rescue27/screening.json) · [Every screening decision](results/rescue27/screen.csv)

**Strata, locked before patching.** With three different-subject, same-relation demonstrations whose answers differed from the target, LFM recovered 887 facts. It recovered 410 under the first CounterFact paraphrase and ranked the correct answer first on 870 bare prompts using summed continuation log probability over 5–50 same-relation candidates. The checks overlap. At least one passed on **1,160 dark** facts. The remaining **636 absent** facts failed all three probes. Failing three checks does not prove that a fact is absent from LFM's weights. [Per-check outcomes](results/rescue27/checks.csv) · [Overlap counts](results/rescue27/counts.json)

| Key in the bare prompt | Dark rescued | Fitted minus key, pp (95% CI) | Absent rescued | Fitted minus key, pp (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Fitted, original subject | 313/1,160 (27.0%) | Reference | 91/636 (14.3%) | Reference |
| Unrestricted shuffle | 92/1,160 (7.9%) | +19.1 (+16.6 to +21.6) | 7/636 (1.1%) | +13.2 (+10.8 to +15.7) |
| Relation-preserving shuffle | 165/1,160 (14.2%) | +12.8 (+10.3 to +15.3) | 35/636 (5.5%) | +8.8 (+6.3 to +11.3) |
| Random orthogonal, matched scale | 91/1,160 (7.8%) | +19.1 (+16.7 to +21.6) | 4/636 (0.6%) | +13.7 (+11.2 to +16.2) |
| Training mean | 83/1,160 (7.2%) | +19.8 (+17.3 to +22.4) | 7/636 (1.1%) | +13.2 (+10.8 to +15.7) |
| Relation mean | 179/1,111 (16.1%) | +11.9 (+9.2 to +14.7) | 37/605 (6.1%) | +8.9 (+6.4 to +11.6) |
| Other subject, same relation and answer | 339/1,012 (33.5%) | −3.3 (−6.4 to −0.2) | 145/562 (25.8%) | −10.1 (−13.7 to −6.6) |
| Other subject, same relation and different answer | 96/1,160 (8.3%) | +18.7 (+16.3 to +21.2) | 4/635 (0.6%) | +13.7 (+11.2 to +16.2) |
| LFM’s own three-shot state | 185/1,160 (15.9%) | +11.0 (+8.4 to +13.8) | — | — |

Each difference compares the fitted key to that row’s intervention on the same facts. The intervals are paired 95% percentiles from 10,000 resamples of whole subject groups within relation. Subjects spanning multiple relations stay together in a stratum defined by their set of relations. A relation mean requires at least one landmark for that relation. An alternate key requires another donor-known subject with that relation and answer constraint. On the 981 dark and 545 absent facts supporting all eight non-ceiling conditions, fitted minus relation-preserving shuffle was +14.8 and +9.7 points, respectively. The recipient's own contextual state is an empirical reference and reached 15.9% when patched into the bare prompt. [Paired estimates, discordances and common support](results/rescue27/estimates.csv) · [Per-fact interventions](results/rescue27/conditions.csv)

**Which reading fits?** The donor key conveyed information about the **answer class**. The relation-preserving shuffle helped more than the global shuffle, yet the fitted key beat both, even among three-check failures. That rules out a pure relation nudge and an effect confined to dark facts on these prompts. Strict subject-specific import also missed its prediction: a different subject with the right answer rescued more facts on the matched comparisons. Choosing that control uses the known answer; it tests what the key carries. The observed rescue could use knowledge that the three checks failed to expose. The dark advantage over the relation shuffle exceeded the absent advantage by 4.0 points (95% interval +0.3 to +7.5). [Between-stratum comparison](results/rescue27/stratum_difference.csv)

**Why did a different subject sometimes do better?** The alternate could come from a fact LFM already recalled or a subject used in fitting or layer selection. In the absent stratum, when the alternate was both previously seen in the design and recalled by LFM, it rescued 69/102 versus 32/102 for the original subject. When the alternate was outside the design and LFM also missed it, those counts were 49/388 versus 40/388, a difference of +2.3 points (−1.3 to +5.9). In a post-hoc check I required *both* alternates to meet the original donors’ eligibility criteria. On those identical targets, same-answer versus different-answer alternates rescued **46 vs. 17 of 282 dark facts** (+10.3 points, +6.0 to +14.5), and **16 vs. 2 of 218 absent facts** (+6.4, +3.2 to +9.6). The original subject rescued 54 and 20 on those subsets. Matching the sources this way removed the clear advantage for replacing the original subject, while preserving the effect of sharing the answer. [Alternate-source breakdown](results/rescue27/alternate_source.csv) · [Matched alternate subjects](results/rescue27/matched_alternates.csv)

**Sensitivity and donor size.** On the original test split, fitted minus relation-preserving shuffle was +11.8 points for 229 dark facts (+6.1 to +17.5) and +5.3 for 132 absent facts (+0.8 to +10.6). Applying the first pass’s three-shot criterion to the full eligible pool gave 268/887 fitted versus 146/887 shuffled, +13.8 points (+10.7 to +16.7). An independent numerical evaluation of candidate likelihoods changed five stratum assignments and gave +12.8 and +8.7 points on dark and absent facts. On 502 eligible facts both donors recalled and neither design had used, the 27B key rescued **202/502 (40.2%)** and the 2B key **176/502 (35.1%)**, a paired +5.2 points (+1.2 to +9.2). This comparison changes checkpoint, training history, quantization and landmark set along with parameter count. [Sensitivity estimates](results/rescue27/estimates.csv) · [Rank replay](results/rescue27/rank_sensitivity.csv) · [Donor overlap](results/rescue27/secondary_screen.json)

The fitted advantage over the relation-preserving shuffle was concentrated on familiar answers. It was +14.9 points on 957 dark facts whose answer appeared among the landmarks and +2.5 on 203 whose answer did not. For absent facts the differences were +13.3 (406 seen) and +0.9 (230 unseen). The advantage also appeared on nonmodal landmark answers (+13.7 dark, +7.1 absent). Across dark facts, it was +33.6 points for developer (P178, 134 facts) and +5.6 for manufacturer (P176, 144 facts). These descriptive comparisons retain the different relation and answer mixes in each subset. [Breakdowns by relation, answer overlap and modal answer](results/rescue27/breakdowns.csv)

### Does a rotation learned from ordinary prose rescue unseen answers?

I replaced all 1,121 factual landmarks with 1,121 word-ending states from nine books of narrative fiction. Both models saw the same prose prefixes. I excluded every CounterFact subject and answer string from the text and fitted both 256-PC bases, rotation, scale and means on prose alone. The layers, intervention and 1,796 rescue cases stayed fixed. On 256 other word endings in two held-out books, the mapped donor state had a mean centered cosine of **0.383** with the actual recipient state, versus **−0.012** for shuffled prose correspondences. The map learned a measurable correspondence on its own task. [Gutenberg corpus](https://www.nltk.org/book/ch02.html#the-gutenberg-corpus) · [Landmarks](results/plain_prose/anchors.json) · [Held-out alignment](results/plain_prose/held_prose.json)

| Answer in original fact landmarks? | Cases | Original fact fit | Prose fit | Shuffled prose fit | Prose fit minus shuffle, points (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seen | 1,363 | 389 (28.54%) | 81 (5.94%) | 72 (5.28%) | +0.66 (−0.44 to +1.76) |
| Unseen | 433 | 15 (3.46%) | 8 (1.85%) | 9 (2.08%) | −0.23 (−1.39 to +0.92) |

The eight unseen-answer rescues all came from the 203 dark facts. A shuffled prose map also rescued eight of those 203. For the other 230 facts, which had failed all three recovery checks, the prose map rescued zero and its shuffle rescued one. Giving the prose map the wrong subject from the same relation rescued 9/433 unseen-answer facts. **A shared codebook for familiar factual answers** is the description supported by the rescue results. The prose experiment shows that shared geometry can be measured in ordinary text while providing no clear factual rescue advantage. A single corpus, landmark count and layer pair leave open what other prose maps could do. [Paired estimates](results/plain_prose/estimates.csv) · [Per-fact results](results/plain_prose/trials.csv)

## Scope

On a numerical replay with stock Transformers recurrence, the Qwen recipient generated the donor answer on 46/190 LFM, 62/204 Mamba and 37/144 LLaDA interventions. The fused implementation used in the primary sweep had given 45, 62 and 37. Occasional greedy completions changed with the batch or numerical implementation. The paired transfer gains survived this check.

All 21,906 distinct CounterFact records in this analysis have single-word answer labels. In the first pairing, 91–93% of the donor answers in each direction also appeared in that map’s training facts. The fitted map succeeded on only 0–2 of the 12–17 trials per direction with unseen answer strings. These small subsets leave transfer to new answer categories unresolved. Rates in the main table average across the tested relation mix. [Answer overlap by direction and pairing](results/answer_overlap.csv)

These results concern short English factual prompts that the participating models could already complete, apart from the rescue experiments on donor-known recipient misses. They cover a single subject-disjoint split, two pairings and a small validation layer grid. Relation frequency and tokenization affect the available trials. Country tests and alternative swap sites were added after inspecting the primary data. A successful intervention establishes functional transfer in these checkpoints. The label-preserving control limits what the benchmark can establish about learning a unique geometry of individual subjects.


## From shared structure to a model upgrade

The Platonic Representation Hypothesis proposes that different training signals can lead models toward shared statistical structure. It leaves open which layer encodes a relationship and how each model uses it. The input table and later transformations learn together. Editing them separately lets us ask where an apparent gain enters the computation. Here a mapped intermediate state could redirect what a frozen recipient recalled. That is an operational test of compatibility on a specific factual task. [Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html)

A permanent edit asks a different question. The input-embedding experiment changes the token vectors LFM starts with and tests whether a stronger donor contributes anything beyond controls built from LFM. The contextual experiment changes how LFM represents a question before answering. There, making held-out similarities more like Qwen's had no clear incremental benefit for free-response F1. [Input embedding report](../2026-12-07-kimi-embeddings/REPORT.md) · [Contextual report](../2026-12-07-contextual-distillation/REPORT.md)
