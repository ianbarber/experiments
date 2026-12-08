# Bringing LFM’s intermediate states closer to Qwen’s did not improve free-response F1

Two models can represent similar questions similarly and still use those representations differently. To test whether closer agreement helps, I gave every LFM adapter the same 768 Qwen answers. I changed which pairs of questions LFM was trained to represent alike. On 256 held-out questions, correct supervision raised the correlation with Qwen from **0.645 to 0.725**. The change in answer quality was **−0.45 F1 points** (paired 95% interval **−2.39 to +1.45**). The measurement concerns the state immediately before an answer at one layer in each model. [Estimates](results/summary.json)

## What moved when the geometry moved?

| Student training | Held-out state correlation | Original SQuAD F1 | Original exact match | Alternate SQuAD F1 | DROP numeric accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native LFM | 0.663 | 66.53 | 22.27% | 54.72 | 33.33% |
| Qwen answers only | 0.645 | 85.05 | 73.83% | 75.23 | 21.61% |
| Answers and matched states | 0.725 | 84.59 | 73.83% | 74.06 | 23.70% |
| Answers and shuffled states | 0.648 | 85.21 | 74.41% | 75.60 | 21.09% |

The auxiliary loss had the intended effect on both training seeds. Relative to answer-only training, correlation rose from 0.649 to 0.722 on seed 42 and from 0.641 to 0.728 on seed 43. F1 moved **up 0.66 points** on the first seed and **down 1.57** on the second. Shuffling the teacher states while keeping the genuine teacher answers gave 0.648 mean correlation and 85.21 F1. The matched-minus-shuffled F1 difference was −0.62 points (95% interval −2.64 to +1.19).

![Held-out state correlation and free-response F1, paired by training seed.](images/effects.png)

Both panels use the same 256 questions from 46 unseen articles. Each line follows the same training seed across the three kinds of supervision. After adjusting the similarity scores for shared article, question word, lexical overlap and length, the matched, answer-only and shuffled correlations were 0.714, 0.631 and 0.633. Some of the aligned structure survives those surface controls. Whether LFM’s later layers use that structure to choose an answer remains open. [Adjusted correlations](results/adjusted_geometry.json)

Answer training alone gained 18.51 F1 points over native LFM (95% interval +14.46 to +22.51). The mean response shortened from 3.73 to 2.61 normalized words, while the fraction containing a complete reference increased from 83.59% to 90.23%. The teacher scored 90.34 F1. The answer-only student had room to improve further.

## Did the difference carry to another interface?

Under alternate question wording, the matched-minus-answer-only F1 difference was −1.17 points (95% interval −3.37 to +0.97). On 192 numeric DROP questions, matched supervision recovered 2.08 accuracy points relative to answer-only (−1.56 to +5.73). Every trained adapter scored below native LFM. Counting the first integer anywhere in the answer gave 65 correct for native LFM, 52 and 47 for the answer-only seeds, and 51 and 47 for the matched seeds. The small matched-arm advantage under strict numeric scoring disappeared under this looser rule. [DROP scoring check](results/numeric_style.json)

## Design

I used Qwen3.8-27B in four-bit NF4 as the teacher and LFM3-1.7B-Base in BF16 as the student. For each SQuAD question, Qwen saw the same passage and question as LFM and generated a short answer. I saved its 5,120-dimensional block-42 residual at the colon immediately before its answer. The teacher could see the entire passage and question at that point. The answer had not yet been generated. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B) · [LFM checkpoint](https://huggingface.co/LiquidAI/LFM3-1.7B-Base) · [SQuAD](https://huggingface.co/datasets/rajpurkar/squad)

The study sampled 20 pilot questions, 768 training questions and 256 evaluation questions. Each had a distinct paragraph and question, a 35–90 word passage, and short reference spans. No evaluation article appeared in training or the pilot. Evaluation covered 46 articles. Short reference spans determined eligibility. The optimizer saw Qwen's generated answers, including mistakes. All arms used a rank-64 residual adapter with 262,144 trainable weights after LFM block 12. All other LFM weights were frozen.

- **Answers only.** Minimize the mean per-example cross entropy of Qwen’s answer text and a terminating newline, using LFM's tokenizer.
- **Answers plus matched states.** Add an auxiliary loss on LFM's 2,048-dimensional residual after block 16, read at the same pre-answer colon. Within each minibatch, center each model’s state vectors, compute the cosine between every pair of questions, and maximize the Pearson correlation between the two lists of cosines. This requires neither matching vocabulary entries nor fitting a coordinate projection.
- **Answers plus shuffled states.** Use the same loss but assign each question a different Qwen state within its question-word group. The permutation stays fixed within each seed. The genuine teacher answer stays attached to its question.

I paired initialization and minibatch order within seeds 42 and 43, trained each arm for two epochs at learning rate 0.001, and evaluated the final checkpoint. The primary outcome was normalized free-response token F1 under the training prompt. Exact match and alternate prompt wording were secondary. The held-out geometry measurement used all 256 original-format questions together, with correct teacher correspondence for every arm. I added a secondary external task before student training, scoring whole-line numeric answers on 192 DROP validation questions, one per section. Both tasks used greedy generation capped at 16 new tokens and the first nonempty answer line. DROP used a direct numeric prompt, an agreed integer reference and a restricted subset, so its scores apply to this evaluation protocol. [DROP](https://aclanthology.org/N19-1246/)

The question-level scores are averaged across the two paired training seeds. The 95% intervals resample whole SQuAD articles or DROP sections 10,000 times, preserving the paired model outcomes. These intervals describe test-set sampling, conditional on the two training seeds.

## Can LFM use the stronger model’s pre-answer state directly?

I fitted two 256-PC bases and a scaled orthogonal map to the paired pre-answer states from the 768 original training passages. At inference, both frozen models saw the held-out passage and question. I mapped Qwen’s block-42 state into LFM’s block 16 and replaced the state at the final colon once, before LFM produced its first token. No reference or generated answer entered the map. The comparison used all 256 original questions from 46 held-out articles.

| State at LFM’s pre-answer colon | Token F1 | Exact match |
| --- | ---: | ---: |
| Native LFM | 66.53 | 22.27% |
| LFM’s own state reconstructed from 256 PCs | 65.55 | 21.48% |
| Mapped Qwen state, correct question | 62.82 | 17.97% |
| Correct question, map fitted after shuffling within question-word groups | 45.09 | 13.28% |
| Fitted map, different question from the same question-word group | 32.50 | 6.25% |
| Mean LFM training state | 35.66 | 6.25% |

Giving LFM the correct donor question instead of another question gained **30.31 F1 points** (paired 95% article interval +24.82 to +35.65). Correct correspondence during fitting also mattered, by +17.73 points (+13.03 to +22.35). Against native LFM the full replacement **cost 3.72 F1 points** (−7.43 to −0.07). Patching back the exact native state reproduced all original outputs. Each question has a distinct passage. The wrong-query comparison changes both, so it establishes that LFM uses information specific to the passage–question pair. LFM’s own state produced better answers on average. This tests one pair of layers, one full replacement and the original extractive-QA prompt. [Per-question scores](results/injection/trials.csv) · [Paired estimates](results/injection/summary.json)

## What this establishes

Holding teacher answers and update budget fixed separated two effects. The adapters learned more of Qwen’s ordering of question similarities, yet this improvement did not consistently help LFM generate the correct words. The interval still allows a modest accuracy benefit or cost. A correlation at one layer also leaves many properties of the states and their downstream use unmeasured. These results cover one loss weight, one pair of layers and two seeds.

This is a form of intermediate-representation distillation. TinyBERT supervised hidden states in language encoders. Relational Knowledge Distillation transferred relationships between examples, which accommodates differences in hidden width. Dual-Space Knowledge Distillation aligned generative language models across vocabularies. The contribution here is the comparison with both answer-only training and budget-matched training with shuffled states. [TinyBERT](https://aclanthology.org/2020.findings-emnlp.372/) · [Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068) · [Dual-Space Knowledge Distillation](https://aclanthology.org/2024.emnlp-main.1010/)

The companion experiments change different parts of the computation. One swaps a donor’s already-contextualized state into a live recipient. The other edits the static token vectors the recipient starts from. [Plato’s Key replication](../2026-12-04-platos-key/REPORT.md) · [Kimi input embeddings](../2026-12-07-kimi-embeddings/REPORT.md)
