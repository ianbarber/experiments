# Lab notebook, 7 December 2026

## Before the first GPU run

I want to know whether a cross-family teacher’s contextual hidden states add anything to learning from its generated answers. I will use the locally runnable Qwen3.8-27B in 4-bit NF4 and LFM3-1.7B-Base. Kimi's static table was accessible alone, but the full Kimi forward pass does not fit on this machine. I will use short SQuAD passages, with one sampled question per paragraph and disjoint evaluation articles. The intervention is a rank-64 residual adapter after LFM block 12. The three training arms receive identical Qwen answer strings, initialization, examples, order and update budgets. The two auxiliary arms also match cross-question similarities at the same pre-answer colon, using the true or permuted Qwen question correspondence. Different widths and tokenizers therefore pose no matching problem.

My prediction is that answer training helps and the correctly paired state loss improves held-out geometry more consistently than it improves free-response answers. My two sketches use invented differences from answering-only training. If contextual transfer helps, correct targets might give +3 F1 points and shuffled targets 0. If it only moves the geometry, both might give 0 F1 points while the correct-target geometry correlation rises. I will report effects and paired uncertainty across questions clustered by article without a pass threshold.

I will read 20 teacher completions before locking the scoring rule. If generation yields mostly boilerplate or no correct/usable answers, I will repair the interface or stop before training. If the aligned arm does not measurably change held-out state correspondence, I will treat this as a failed manipulation. The planned set is 768 training questions, 256 held-out questions, two training seeds, two epochs per arm, and a second rendering of the same evaluation questions. I will keep all data including teacher mistakes, with empty teacher answers excluded identically if they occur.

## After reading the 20 pilot completions, before training

I inspected all 20 decoded Qwen completions. They typically began with a blank line and then a usable span. Some had extra explanatory words, one repeated the answer label, and some made an incorrect choice. I locked the first nonempty line with a 16-new-token cap, SQuAD normalized token F1 as primary, and exact match as secondary. I keep extra words and incorrect answers. I will train on a space followed by that teacher string and a newline. No reference answer will enter the optimizer.

I fixed the auxiliary loss at 1 minus the Pearson correlation of off-diagonal pairwise cosine similarities, after centering the hidden states within a minibatch. I will add this at unit weight to mean per-example answer cross entropy. The teacher state is after block 42 of 64; the student readout is after block 16 of 24. Both are taken at the final prompt colon, before the model sees an answer. The shuffled control permutes teacher targets within question-word groups. I will train 96 steps per arm (batch 16, AdamW 0.001, two epochs if all answers are nonempty, gradient norm capped at 1) and use the final checkpoint for every comparison. Held-out geometry uses the entire original-prompt sample and correct Qwen correspondence for every arm. Accuracy uncertainty will resample whole evaluation articles with the two seeds kept together.

## Amendment during teacher extraction, before student training or evaluation

I added a second, out-of-domain free-response check to distinguish transfer on fresh articles from transfer to a different task. I will freeze all six adapters and ask for numeric answers on 192 DROP validation passages, one question per section, with a single agreed integer reference. The sample is seeded 42 with a 35–180 word limit. I will use a direct numeric prompt and score a whole-line numeric answer, allowing commas, terminal periods and the standalone number words zero to twenty. No DROP labels, text or hidden states enter training or model selection. This is a secondary transport check, conditional on this subset.

## Teacher extraction completed

I cached all 768 training and 256 evaluation states in addition to the 20 pilot states. All 768 training answers were nonempty, so every arm receives 96 updates. Qwen scored 55.99 exact match and 78.65 F1 on the training selection, and 75.39 exact match and 90.34 F1 on held-out questions. SQuAD validation commonly supplies multiple reference answers per question. The evaluated teacher is the NF4 checkpoint under the same 16-token answer convention.

## Native baseline and geometry diagnostic

Native LFM scored 66.53 F1 on the original questions and 54.72 on the alternate rendering. Its held-out similarity correlation with Qwen was already 0.663. Before inspecting any trained arm, I added a descriptive check for obvious shortcuts in that correlation. On the held-out pairs I will regress each model’s cosine similarities on shared article, shared initial question word, bag-of-words overlap of passages and questions, and the mean and absolute difference of log lengths for passages and questions. I will correlate the residuals and report the statistic separately. This in-sample descriptive adjustment cannot remove every shared surface feature.

The first answer-only seed raised original-prompt F1 to 84.18. Its correlation with Qwen was 0.649. Answer distillation is an active baseline on this task.

The large exact-match change prompted an output-style check. I will count normalized answer words and whether the generated line contains a complete nonempty normalized reference as a contiguous phrase. This latter measure tolerates unsupported extra material and is only a verbosity diagnostic.

With seed 42, the aligned arm reached 0.722 held-out correlation and 84.84 F1. The shuffled arm reached 0.637 correlation and 86.08 F1. Correct correspondence moved the measured geometry, but the ordering of answer quality differed from the ordering of geometry. I kept the original settings for the second seed.

## DROP diagnostic after seeing the first paired seed

Native LFM got 64 of 192 numeric answers correct, versus 45 for the first answer-only adapter. I will keep the predeclared whole-line score and replay the same frozen checkpoints to count numeric formatting failures and looser first-integer accuracy. The loose rule takes the first standalone integer or zero-to-twenty number word in the first nonempty line. This can credit an intermediate number in an incorrect explanation, so it is a diagnostic.

## Final readout

I completed all six 96-update fits. The two-seed primary difference was −0.45 F1 points for correctly matched states versus answer-only, with a paired 95% interval of −2.39 to +1.45. The state correlation rose to 0.725 from 0.645 and stayed higher after removing simple article, lexical and length features. This follows the second sketch. I see clear transfer of the measured similarity structure and no consistent additional answer gain. The alternate-prompt result was −1.17 points, and the numeric result was +2.08 with its interval spanning zero.

All six adaptations lost strict numeric accuracy versus native LFM, and fewer of their answers consisted of a single number. The replay reproduced every strict numeric decision. Taking the first number anywhere in the response gave native 65/192, answer-only 52 and 47, aligned 51 and 47, and shuffled 54 and 51. The small apparent numeric advantage of aligned over answer-only disappeared under this scoring check. I stopped with the planned two seeds and retained the original endpoints.

I revised the brief and headline figure to show the geometry manipulation next to the primary behavioral readout, with each seed visible. The shuffled control keeps the same genuine answers in training. The revised interpretation distinguishes the increased agreement at this layer from any general claim about all hidden-state distillation.

## 2026-12-08 · Direct pre-answer state injection, before inference

I will use the same 768 training prompts and 256 held-out questions from 46 separate evaluation articles. I will fit centered 256-PC bases and a scaled orthogonal map from Qwen3.8-27B block 42 to native LFM block 16 at the colon immediately before an answer. Only prompt states enter this fit. I will replace LFM's entire colon residual at prefill with the mapped Qwen state for that query and allow native LFM to generate freely under the original prompt and scorer. The inputs to the donor are passage and question only. No optimizer, adapter, layer search or dose tuning enters this comparison.

I will compare native, exact native-state replay, native state reconstructed through its 256 PCs, training-mean state, a map fitted on question-word-preserving shuffled correspondences, and a fitted state from a different held-out question of the same question-word group. Primary behavioral comparisons are paired token F1 against native and against the wrong-question donor; exact match is secondary. I will resample articles 10,000 times. My prediction is that the correct donor beats the wrong donor but full replacement may also discard native information. Illustrative F1 scores are 73/66/58 for fitted/native/wrong if the intervention improves answers and 61/66/58 for query information without a net improvement. I will stop after this literal single-site swap.

The unmodified model reproduced the saved normalized scores on all 256 questions, and exact self-replacement reproduced each native text. The matched teacher state gave 62.82 F1, the wrong-query state 32.50 and the shuffled training map 45.09. The matched state gained 30.31 points over wrong-query but lost 3.72 to native (paired article interval −7.43 to −0.07). Reconstructing the native state in 256 PCs gave 65.55. The pattern matches the query-information-without-net-improvement sketch. I stopped without tuning the intervention.
