# Lab notebook

## 2026-12-04 · Kickoff, before model inference

I read the Hazy Research post and the experiment guidelines (experiments revision be3c7985a8b4f929f25b204b7ccbfa6a4d370991). I want to know whether a single token from a convolutional or recurrent model can change which subject another model recalls. My positive control is swapping the recipient's own donor-subject token. I need that control in each direction because a recurrent model may already have propagated subject information elsewhere.

I checked the public model configs. LFM3-1.7B-Base, Qwen3.5-2B-Base and Mamba-1.4B each expose a 2,048-wide residual. That removes a width difference from the first comparisons. I chose the small base Qwen for the architecture test and Qwen3.8-27B for a larger post-trained donor test. I verified a local 24 GiB RTX 3090. I plan to load the models sequentially and cache subject keys.

I inspected the original CounterFact file. It contains 21,919 rows, 20,391 distinct subject strings, 34 relations and 821 distinct true target strings. 785 subject strings occur under multiple distinct relations. That gives me a finite candidate pool for a crossed-relation test. All canonical templates have text after the subject placeholder. These counts precede deduplication, tokenization, alias checks, shared-recall filtering and pairing. SHA-256 of the input was d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f. [Input file](https://rome.baulab.info/data/dsets/counterfact.json)

My two kickoff sketches show the percentage of held-out swaps that elicit the donor answer. Every number below is invented. Each row refers to the same ordered model pair and same test subjects.

```text
                            shuffled      fitted       self
If transfer generalizes        5%           35%         50%
If alignment fails             5%            6%         50%
```

A third pattern matters especially for Mamba. If shuffled, mapped and self-swaps are all near 5%, the token intervention has too little leverage in that recipient to answer my question. I will record that failure explicitly.

I drafted the protocol and sent the two sketches for discussion before spending GPU time. My first empirical entry will describe about 20 raw completions per model, what counts as a complete answer in those outputs, and whether I should continue. [Experiment guidelines](https://github.com/ianbarber/experiments/blob/main/GUIDELINES.md)

## 2026-12-04 · Amendment before inference

I retired the proposed performance bars. I predict roughly 35% fitted, 5% shuffled and 50% self-swap on the small hybrid comparison. I will estimate each rate, examine errors and investigate large departures from the sketch. I will use sample sizes to describe uncertainty and rank to determine which maps I can estimate. I will retain weak directions in the results.

## 2026-12-04 · Raw pilot and scorer freeze

I read the 20 disjoint continuations from each of the three base models. The leading article matters (“the BBC”, “the Turkish language”). Several misses answered a different plausible reading (“was formed in 1999”, “was released on DVD”). I accept one optional leading English article and require the entire case-folded label followed by a word boundary or completion end. I keep other paraphrases such as “the Republic of Slovakia” as misses and save the pilot outputs. This estimates literal recall conditional on prompt wording. The data supply subject strings rather than stable subject IDs, so my split groups normalized exact names and can miss aliases.

I will screen the full deduplicated file for the three base models. I cap validation at 128 and test at 512 disjoint swaps per pairing seed to keep the intervention sweep tractable. I freeze layer choices on seed 42 and reuse them for the second pairing. I will screen the two more expensive donors on the small hybrids’ jointly recalled facts, which keeps both donor comparisons on the same footing.

## 2026-12-04 · Small hybrid screen and first transfer

I screened 21,850 valid nonpilot prompts in LFM and 21,847 in Qwen. They gave the literal target on 3,403 and 3,143 respectively, with 2,311 jointly recalled rows. Only 1,384 independent training names remained. I used the planned 256-component rotation. LFM → Qwen gave 45/190 fitted, 10/190 shuffled and 74/190 self on seed 42. A lower self-swap than the sketch accounts for part of the difference from my 35% expectation. I will inspect the reverse direction, compression and the recurrent model. One of the 190 native evaluations gave the donor answer despite passing the original screen, so I will check numerical replay stability.

## 2026-12-04 · Reverse direction and crossed-relation design amendment

I measured 57/190 fitted, 26/190 shuffled and 63/190 self for Qwen → LFM. On the second pairing the fitted estimate moved by one success and the shuffled count fell to 16. I will report both. Stored-key writeback agreed with native decoding on 32/32 checked prompts in each direction.

I counted only three natural held-out crossed-relation prompts with a donor-side relation cue before the subject, spanning two shared subject names. I will report these as individual cases. As a separate diagnostic I will also use the same frozen layers on independent, single-capital, single-language countries from the mledoze country dataset. I will exclude known country aliases from the map-fitting landmarks, including examples where a country appears as the subject of another relation, and use identical recipient prompts for same-relation, crossed-relation, and shuffled interventions. This pairs real facts and lets me check which relation controls the answer. [Country data](https://github.com/mledoze/countries/tree/5d15c0ff8c87ef2f1f8e944093522d4b2de2dd5b)

## 2026-12-04 · Pure state-space model

I screened Mamba in BF16 with the standard Transformers selective scan. It recalled 3,967/21,847 prompts and shared 2,469 with Qwen. On the first 204 pairs Mamba → Qwen gave 62 fitted, 13 shuffled, 75 self. Qwen → Mamba gave 63 fitted, 16 shuffled, 82 self. My concern about replacing one residual in the recurrent recipient did not materialize here. I will keep the residual intervention fixed for the chain and diffusion comparisons.

## 2026-12-04 · Diagnostics chosen before their evaluations

I am testing why shuffling within relation sometimes works and how much the restriction to 256 components costs. For the two initial hybrid directions I will permute training correspondences within relation *and answer*, preserving the answer label exactly, and count any singleton landmarks left intact. I will also fit the rotation on the entire span of the centered landmarks. Two random orthogonal completions on the unseen dimensions give equally good full-width Procrustes fits to the training keys. I will compare their test behavior at the existing layers to the compressed map. These are secondary comparisons on a test set whose headline results I have seen.

The diffusion donor sees the whole factual prompt on its first pass. I will refit its map on extractions with the suffix after the subject removed and the same eight answer masks, at the same layers and on the same examples. This checks how much the result depends on access to words a causal donor cannot see at that position.

## 2026-12-04 · First diffusion result

I ran LLaDA-8B-Base with eight masked answer positions and eight deterministic denoising steps. Its native completions matched 1,807 of the 2,311 facts shared by the two small hybrids. I extracted its subject state on the fully masked first pass. Qwen produced the donor label on 37/144 fitted swaps and 10/144 shuffled swaps. A matched LFM donor gave 36/144 at its own selected layers. This supports transfer out of a masked diffusion model. It leaves transfer *into* a diffusion model open. The suffix ablation uses the already selected LLaDA block 16 and Qwen block 12.

## 2026-12-04 · A surprise in the raw prompts

I checked literal answer strings in both prompts. On seed 42, Qwen → Mamba self-swap worked on 70/108 pairs with neither answer visible and only 5/55 pairs where both subjects' prompts contained their own answers. One pair asks who developed “Honda Passport” versus who produced “Renault 25”. Overwriting the final token leaves the original brand near the start. Relation mix also changes between these subgroups. I will test the proposed explanation on the *same* explicit-answer prompts by moving just the recipient's self-swap to the final token of the answer span inside the subject. I will keep layers fixed and report both pairings. This is an exploratory site comparison.

## 2026-12-04 · Same-subject rescue, geography and swap site

I screened 237 donor-known Qwen misses and 163 donor-known LFM misses. Three distinct training examples were available for 197 and 152. Of those, 137 and 115 both failed a native replay and succeeded with the examples. The fitted keys rescued 22 and 37, but the shuffled keys already rescued 16 and 33. The small differences are surprising given the controls in the original post. I added a training-mean key and a fitted key from an unrelated subject with a different true answer in the same relation to test generic perturbation.

I found 80 countries for which both hybrids gave both correct labels, enough for 40 disjoint country pairs. A language-prompt key made the recipient generate the donor country's capital in 9/40 LFM → Qwen and 14/40 Qwen → LFM swaps. In the other direction across relations, capital-prompt keys produced the donor country's language in 26/40 and 25/40. No crossed trial began with the donor's other-relation label. The language effect can include country-to-demonym morphology, whereas the capital result sometimes requires an unrelated word such as Italy → Rome.

I repeated self-swaps on the explicit-answer subgroup at the token containing the answer. Seed 42 changed from 4/50 to 34/50 in Qwen, 3/50 to 27/50 in LFM and 5/55 to 26/55 in Mamba. Seed 43 showed the same direction for all three. These are recipient self-swaps. They locate an intervention that works for this subgroup, without establishing cross-model alignment at the new position.

## 2026-12-04 · Numerical replay

I checked three greedy tokens against cached generation on eight pilot prompts and a deliberately selected unstable Qwen example. The fused and stock Qwen prefill implementations agreed on seven of nine first tokens. “The original language of That Girl is” had produced both English and French across batches. I will replay the seed-42 fitted, shuffled and self conditions for all three Qwen recipient comparisons using stock Transformers recurrence and the previously fitted maps to measure the effect of the implementation choice on the headline.

## 2026-12-04 · The answer-preserving shuffle

I permuted training partners within the same relation and true answer. LFM → Qwen still worked on 44/190 trials versus 45/190 for exact pairing. Qwen → LFM was 51/190 versus 57/190. This is a more demanding control than shuffling across all answers within relation. It suggests that sharing answer categories across training landmarks can drive much of the measured transfer. The first permutation had left 156 singleton subjects intact. I will remove singleton groups, refit exact-pair and answer-preserving maps on the identical reduced training set, keep every partner different in the latter, and test both seeds across all six directions. Success here would qualify what subject correspondence is needed during fitting.

## 2026-12-04 · Chain, compression and suffix ablation

I found 43/154 chained successes versus 44/154 direct on the first three-way test, and 46/155 versus 48/155 on the second. I fixed the Mamba and Qwen endpoints and chose the intermediate LFM layer on validation. The two full-width completions recovered similar transfer on the hybrid comparisons, and the 256-PC maps retained 45 of the full map’s 47–48 successes in aggregate into Qwen and 57 versus 63–66 into LFM. These are comparisons of counts, not necessarily the same successful subjects.

I removed the full prompt suffix after the LLaDA subject, kept the answer canvas fully masked, and refit on identical landmarks. Qwen produced the donor answer on 38/144 versus the full-prompt donor’s 37/144 on seed 42 and 36/144 versus 38/144 on seed 43. Later prompt words are dispensable for this measured effect.

I loaded Qwen3.8-27B in NF4 with BF16 computation and used its raw text continuation on the same frozen scorer. The 20 pilot outputs include direct factual continuations, articles and alternate interpretations, much like the smaller checkpoints. This run changes size, training and precision together.

## 2026-12-04 · Qwen3.8 on the local GPU

I found 1,867 Qwen3.8 completions matching the target among 2,311 small-hybrid-known facts. On seed 42 its fitted keys into LFM gave 45/150 donor answers versus 14 shuffled and 59 self. On matched training and test facts the smaller Qwen donor gave 46/150. The second Qwen3.8 pairing gave 50/150. The large donor extends the result to the requested checkpoint at NF4 precision. One large donor and a jointly changing training recipe and precision do not identify a scaling effect.

## 2026-12-04 · Final checks and interpretation

I removed all unchanged subject matches from the answer-preserving shuffle and reran the six directions. On seed 42 these maps retained 46–81% of the exact-pair gain over the relation-only shuffle. The largest loss was Mamba → Qwen, where exact landmarks gave 57/204, same-answer mismatches 36/204, and relation-only mismatches 18/204. Both seeds preserved this ordering in every direction. Ordinary factual transfer generalizes across these checkpoints, and matching the answer class supplies a surprising amount of alignment.

I reran all three seed-42 Qwen-recipient comparisons with stock Transformers recurrence. The fitted counts were 46, 62 and 37 versus 45, 62 and 37 with the fused implementation. The numerical differences I saw in individual completions barely changed these rates. For the two verified-miss pools, the mean keys recovered 19/137 and 13/115, and wrong-subject keys recovered 12/136 and 20/115. I regard rescue specific to the correct donor key as unresolved against the shuffled-map control. I closed the study after both pairings and the planned diagnostic replays.

## 2026-12-05 · Publication review

I checked answer-label overlap after holding out subjects. On the first pairing, only 12–17 trials in each direction used a donor answer absent from the map’s training examples. The fitted map succeeded on 0–2 of those trials per direction. I restricted my interpretation to transfer on held-out subjects in this factual benchmark.

One subject appeared in two of the 115 verified LFM misses. I recomputed rescue intervals by resampling whole subjects in both directions. The fitted-minus-shuffled gains stayed at +4.4 and +3.5 percentage points, with 95% intervals of −2.9 to +11.7 and −6.1 to +13.2. I also clarified that the answer-preserving comparisons kept the layers chosen by exact-pair validation. The headline swap counts are unchanged.

## 2026-12-08, before the expanded rescue screen

I am extending the same intervention on factual recall in this entry. I inspected the saved 20 raw large-donor pilot completions. Some immediately produce the marked answer and then keep writing, while others start with other entities or commentary. The original greedy prefix scorer measures this difference. I verified the recorded 24 → 3 layer choice and 1,121-landmark design. Nine dataset relations have no landmark for a relation-mean key. I will record missing controls and retain those facts for the primary comparison.

I wrote the full eligibility, check construction, controls, paired analysis and stopping rule in PLAN.md before loading either model. In illustrative percentages, import would look like fitted/within/global of 22/8/4 dark and 13/4/2 absent. Unlock would give 22/8/4 and 3/3/2. A nudge would give 20/19/6 and 7/7/2. I lean toward the last pattern. I will run all available facts, include the test-only sensitivity, and treat few dark facts or intervals compatible with multiple readings as unresolved.

I kept the extended donor screen in separate scratch files. Reconstructing the original landmark PCA produced the recorded leading and 256th singular values for both donor maps and the recipient. The 27B global permutation preserves 11.4% of landmark relations by chance, compared with 100% for the within-relation permutation. I also checked that tokenizing each original bare prompt plus the gold answer separates exactly at the scoring boundary on all 21,906 distinct facts. Three different-subject demonstrations were available for each fact.

The donor completed all 21,919 canonical prompts, including the 13 records that duplicate a normalized fact. It recalled 4,154 raw records and 4,150 distinct facts. On the 2,311 prompts from the original, highly selected screen, two hit/miss decisions changed under this batching. I kept the old decisions for landmark membership and used the new screen for rescue eligibility.

LFM missed 1,808 donor-known distinct facts on replay. Four lacked a usable subject position. Five more shared a subject with a landmark and three with a validation swap. I locked 1,796 eligible facts, including 361 on the original test split. I ran the smaller donor on the eligible pool and kept its own design exclusions for the paired donor comparison.

Of the 1,796 facts, 1,160 passed at least one recipient check and 636 failed all three. The fitted map beat the relation-preserving shuffle on both strata. A different donor subject with the same answer did even better, especially on the three-check failures. This differed from my nudge prediction. Before examining that advantage by alternate-source status, I will make one descriptive check using existing rows. I will separate alternates LFM already recalled, alternates whose subjects entered the map or validation, and alternates excluded from both uses that LFM also missed. These distinctions matter because each original subject was donor-known, recipient-missed and unseen by construction. The alternate choices were not matched on these properties. I will make no new patches.

In a separate check of candidate likelihoods, I scored full candidate continuations in a single causal forward pass per fact. One of 24 seeded items changed between ranks one and two relative to the shared-prefix implementation. I will repeat this check for every eligible fact, retain the prespecified strata, and report the primary contrast under the alternative numerical evaluation. I will also inspect the top-score margin on the discrepant audit case.

For an answer-class comparison with balanced source eligibility, I will also restrict to target facts for which *both* alternate donor subjects were outside training/validation and missed by LFM. I will compare the two existing alternate-key scores on those same target facts.

I measured 313/1,160 fitted vs. 165/1,160 within-relation and 92/1,160 global on dark facts. On absent facts the scores were 91/636, 35/636 and 7/636. Paired subject-group intervals for the fitted advantage over the within-relation shuffle were +10.3 to +15.3 points (dark) and +6.3 to +11.3 (absent). For the three-shot passers it was +13.8 points. The original test split retained both advantages. The frozen 27B map beat the 2B map by 26 rescues on the 502 common eligible facts.

For absent targets whose same-answer alternate LFM already recalled and whose subject entered the design, the alternate rescued 69/102 against the original subject's 32. With an unseen, recipient-missed alternate it was 49/388 against 40. When both alternates met source eligibility, same-answer beat different-answer by 10.3 points dark and 6.4 absent. The clear overall advantage for replacing the original subject did not persist on these matched sources, while the answer-class advantage did.

The full-sequence likelihood replay gave a gold margin of 0.125 nats on the discrepant pilot item. Across all 1,796 facts it changed 87 ranks, 10 first-place decisions and five dark/absent assignments. Repeating the fitted-versus-within-relation contrast gave +12.8 and +8.7 points. I retain the original strata. My nudge prediction underestimated how much the matched donor contributed. The result supports transfer of answer-class information on both strata, and leaves actual absence of recipient knowledge unresolved. I stopped after the specified tests and the two recorded diagnostics.

## 2026-12-08 · Ordinary prose landmarks, before inference

I will replace the 1,121 CounterFact landmarks with 1,121 distinct paragraph/word anchors from public-domain narrative fiction in NLTK's Gutenberg collection. I will match the final token of the same word in the same text prefix in both models. Each prefix will contain ordinary running text and exclude all normalized CounterFact subject and answer strings. These strings are an exclusion list only. No benchmark question, answer label or factual pairing enters the fit. I will use one anchor per paragraph and unique anchor words, seed 42, and reserve 256 other anchors in two disjoint books to check whether the prose map predicts paired prose states above a global shuffle. I will fit both 256-PC bases, the mean, scale and Procrustes rotation exclusively on prose, at the original blocks 24 → 3.

All 1,796 original targets, their donor states and dark/absent status stay fixed. Seen/unseen always refers to the original fact landmarks. I will compare correct prose correspondence to permuted prose correspondence, to a prose-mapped different-answer donor from the same relation, and to fresh runs of the original fitted and relation-shuffled maps. I will resample whole subject groups within relation 10,000 times, with separate estimates by original answer overlap and dark/absent. Hypothetical fitted/shuffled rescue on unseen answers could be 12%/3% if prose supplies transferable geometry, or 3%/3% if familiar answer classes drive rescue. I expect modest prose alignment and a smaller causal effect than the factual map. A useful held-out prose fit is a prerequisite for interpreting a negative transfer result. I will stop after this map and these controls.

The first run aligned held-out prose states, but the prose fit recovered six of the 433 unseen-answer facts versus nine for a shuffled prose fit. Reconstructing the original factual map with four BLAS threads changed seven fitted rescue decisions relative to the archive. I will replay with the original six-thread setting and include a globally shuffled factual map so that the two fits can also be compared against the same kind of null. The original within-relation control stays in the results. The first run preceded this numerical check.

The six-thread factual replay matched every archived fitted, global-shuffle and within-relation-shuffle decision. The prose map's held-out centered cosine was 0.383, versus −0.012 for shuffled correspondence. On original landmark-seen answers it rescued 81/1,363 versus 72/1,363 shuffled. On unseen answers it rescued 8/433 versus 9/433 (−0.23 points, paired 95% interval −1.39 to +0.92). The different-answer donor also gave 9/433. All eight matched prose rescues came from dark facts. I retain shared codebook as the interpretation of factual rescue. The positive held-out prose correspondence measures geometry in a different domain. I stopped after this comparison.
