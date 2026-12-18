# Repeating a few products helped a small decoder learn the rest

In one catalog, the answer to “The official color for Jade Storm 43 is …” was **orchid**. A model could learn that the next word should be a color quite quickly. Learning which color belonged to this particular product took much longer.

[Zucchet et al., *How do language models learn facts?*](https://arxiv.org/abs/2503.21676v2) report a plateau between those two abilities in synthetic biographies. They also show that a model can learn faster if training starts with a subset of the population. The interesting question is whether that helps the subjects that missed out on early practice.

**It did in all five pairs.** At step 2,048, models that had started on a subset answered 81.3% of questions about the other products correctly. Models that could sample those products from the first update scored 7.8%. Each model had processed 15,728,640 prediction targets.

## What changed from the paper

I kept the independent facts, shuffled sentences, per-subject wording split and comparison with a predictor that knows only the field. I changed the domain, model scale and tokenization. The aim was to check the shape of the learning curves and the direction of the effect in [Figure 2](https://arxiv.org/pdf/2503.21676v2#page=4) and [Section 3.2](https://arxiv.org/pdf/2503.21676v2#page=8).

| Choice | Paper’s default setup | Catalog |
|---|---|---|
| Subjects | 64k synthetic people | 16,384 products and 1,024 additional unseen products |
| Facts per subject | Six attributes, some with multiple tokens | Six one-token values with 64 choices per field |
| Phrasings per subject and field | 20 for training, five held out | Same split with new templates |
| Decoder | Eight layers, 44M parameters excluding embeddings | Four layers, 3.12M parameters including embeddings |
| Tokenization | SentencePiece | 653-token word vocabulary |
| Updates | 16k, batch size 128 | 5,120, batch size 128 |

For each seed I generated unique three-token product names and independently drew a color, material, origin, supplier, warehouse and bin for each one. That gave 98,304 fixed catalog facts. Every exposure drew a training phrasing for each field and shuffled the six sentences. Every sentence repeated the name. Wording held out for one product could occur with another.

I trained a [SmolLM2-style](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json) decoder from scratch on all next tokens. The two models in each pair shared initial weights, facts, evaluation prompts and optimizer settings. Each processed 655,360 records of 60 targets each, or **39,321,600 targets**.

- **Uniform** sampled with replacement from the entire catalog throughout.
- **Subset first** sampled with replacement from 2,048 randomly assigned products for 512 updates. From update 513 onward, the two models received identical batches, down to sentence order.

By step 2,048 an outside product had received 12 exposures in expectation under subset first and 16 under uniform. Extra practice on those products cannot explain the advantage.

## The plateau and the switch

I measured fact loss as the mean negative log probability of the correct value. A predictor that knows the field and assigns equal probability to its 64 values achieves ln(64) ≈ 4.16 nats. Top-one accuracy in expectation is 1.56%. The models compete over the full vocabulary.

![Uniform loss levels off near 4.16 nats. The subset-first curve spikes at expansion and then falls below that level earlier.](images/loss.png)

Each curve averages five runs on fixed samples of 1,024 catalog products with six held-out sentences each. Shading spans the seed range. The blue curve follows the field-only baseline between roughly steps 256 and 1,024. The orange curve crosses below it soon after the 512-step switch.

Uniform loss went from 6.54 nats at initialization to 4.23 at step 256, 4.17 at step 1,024 and 0.66 at the end. With early repetition, loss actually rose to 5.95 at the switch. The model already got **91.9%** right on the early subset while scoring **1.6%** on the rest. Confident errors can drive loss up even as more top guesses become correct. Just 64 updates later the early group fell to **10.9%**. Accuracy then rose in both groups.

I counted recall as sustained at the first of three consecutive evaluations with at least 10% correct across the catalog sample. This skips the short-lived rise at the switch. Ordinary evaluations were 64 steps apart. A second timing measure used three checks at least 5% below the field-only loss. These are local definitions.

| Seed | Sustained 10%, uniform | Sustained 10%, subset first | Outside at 2,048, uniform | Outside at 2,048, subset first |
|---|---:|---:|---:|---:|
| 11 | 2,816 | 768 | 4.02% | 81.98% |
| 22 | 2,112 | 768 | 9.00% | 83.07% |
| 33 | 2,304 | 768 | 6.57% | 84.00% |
| 44 | 2,368 | 896 | 5.49% | 76.97% |
| 55 | 1,920 | 896 | 13.82% | 80.54% |

Median onset moved from **2,304 to 768** updates. Median time to the loss threshold moved from **2,112 to 768**. The [outside-product curves](images/recall.png) show the advantage over the full run. Step 2,048 is a retrospective illustration of that gap.

## How much persisted?

Each regular evaluation used a fixed sample of 128 early and 896 other catalog products, plus 1,024 products absent from training. The model got the correct preceding text, so earlier facts might help it identify a product. At the final checkpoint I also tested **all** five held-out sentences for each catalog fact in isolation, supplying only the prefix up to the answer.

| Measure | Uniform mean | Subset-first mean | Mean paired change [95% interval] |
|---|---:|---:|---:|
| Steps to sustained 10% | 2,304 | 819 | −1,485 [−1,946, −1,023] |
| Outside products at step 2,048 | 7.8% | 81.3% | +73.5 [67.8, 79.3] pp |
| Final catalog sample | 87.8% | 100% | +12.2 [−12.0, 36.5] pp |
| Final isolated catalog sentences | 82.56% | 99.9998% | +17.4 [−13.9, 48.8] pp |
| Final accuracy on unseen products | 1.50% | 1.52% | +0.02 [−0.18, 0.23] pp |
| Final confidence on unseen products | 39.4% | 58.7% | +19.3 [5.5, 33.0] pp |

Changes subtract uniform from subset first. Percentage differences are in percentage points. I calculated Student’s t intervals on **five paired seed differences** with four degrees of freedom. Each seed changed the catalog, initialization and draws. The intervals are descriptive. I extended the run count after seeing early results and chose the illustrated checkpoint after inspecting the curves. The many correlated sentences do not give millions of independent observations.

Across 2,457,600 isolated catalog prompts per schedule, the subset-first models missed **six**. The uniform models got 2,029,065 correct. Their 82.56% was close to the 82.60% on just the first sentence of each sampled record. By the end, uniform seed 55 had nearly caught up while seed 11 still scored only 53.30% on the regular sample. The size of the final benefit is uncertain.

For unseen products, the probability assigned to the top guess rose far above accuracy. The fraction of all probes answered wrongly with probability above 50% reached 58.1% under subset first and 26.9% under uniform. This resembles the overconfidence in [Figure 5](https://arxiv.org/pdf/2503.21676v2#page=9). Every prompt here forced a prediction about a randomly assigned value.

## Verdict and limits

Early repetition accelerated learning even for products excluded from the first 512 steps. The strongest evidence is the timing difference across seeds. The result concerns one catalog size, one switch time and one small model trained on regular templates. It gives no estimate of the benefit on ordinary prose or at larger scales.

The scheduling comparison changes both repetition and early diversity. It cannot identify the internal mechanism. This experiment did not intervene on attention as in [Figure 3](https://arxiv.org/pdf/2503.21676v2#page=5), vary the population size, or test forgetting during fine-tuning. The [later attention experiment](../2026-12-17-attention-recall/) asks a separate question about wording changes in trained models.
