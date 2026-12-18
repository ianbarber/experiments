# Lab notes · Learning facts in a product catalog

I reconstructed the December 15 work on December 16 from my saved runs and notes, then prepared this public entry on December 17. I did not record mock figures, a stopping rule or a preregistration before training. The thresholds and highlighted step below describe the observed runs.

## December 15 · Setup and first mistake

I wanted to see whether the plateau in [How do language models learn facts?](https://arxiv.org/abs/2503.21676v2) would show up with a small decoder and a different kind of subject. I kept six independent facts per subject and gave each one 20 training phrasings and five held-out phrasings. A three-word name let me make many products out of a small vocabulary. For the schedule comparison, I wanted to know whether the 14,336 products left out at first would benefit once they became eligible for training.

I used a four-layer, width-256 decoder on local-3090. With 653 tokens and tied embeddings it had 3,118,592 parameters. I trained on every next token and logged a separate loss on just the six answers.

Looking at a saved example caught an indexing mistake. The prompt already included the right answer, and I was scoring the period. I interrupted the run and discarded its measurements. I moved the logit back one position, restarted from scratch and added a test in which an oracle supplies only the six correct values. Counting the initial beginning-of-sequence token at position zero, the first answer is token 9. I need the logits at position 8.

## December 15 · Pilot and change of sample size

The corrected uniform pilot on seed 1 got 41.75% of answers right on held-out wording at step 4,096. I extended the main comparison to 5,120 steps and excluded the pilot.

I started with three planned pairs. I paired initial weights, catalog and evaluation records. In one arm I mapped the same random draws into the first eighth of the shuffled catalog through step 512. Once I removed that restriction the training batches matched. Each run used 128 records per update, AdamW with a cosine schedule from 0.001 to 0.0000001, and 39,321,600 prediction targets.

I lost the training queue during a restart. The first model was still training, so I checked that it finished and saved its weights before starting the remaining jobs. The first two uniform models finished at 53.30% and 98.65%. I added two pairs to show more of that spread. That was a decision informed by results. I kept all five pairs and used the final checkpoint at step 5,120 for each model.

## December 15 · What happened at expansion

The subset-first models briefly cleared 10% overall near the end of the restricted phase. I split the evaluation by group. The early products were at 91.9% correct at step 512, then fell to 10.9% at 576. Products outside the subset were at 1.6% at the switch. A single crossing could be dominated by that early group, so I looked for three consecutive checks at or above 10%. The ordinary spacing was 64 updates.

| Seed | Uniform onset | Subset-first onset | Uniform final recall | Subset-first final recall |
|---|---:|---:|---:|---:|
| 11 | 2,816 | 768 | 53.30% | 100% |
| 22 | 2,112 | 768 | 98.65% | 100% |
| 33 | 2,304 | 768 | 95.31% | 100% |
| 44 | 2,368 | 896 | 91.63% | 100% |
| 55 | 1,920 | 896 | 99.98% | 100% |

The clearest difference was on products that had to wait. By step 2,048 they were at 81.3% correct with early repetition and 7.8% under uniform sampling. I also saw confidence rise on products never sampled for training, despite accuracy staying close to 1 in 64.

## December 15 · Removing the earlier sentences

The first sentence in a record was harder for the uniform models than the average sentence. I checked every held-out phrasing without the rest of the record. Across all five seeds I got 82.56% correct under uniform sampling, close to the 82.60% on the first sentence alone. The subset-first models missed six of 2,457,600 prompts. I stopped with the timing result. The curves alone could not tell me which internal computation changed.

## December 17 · Preparing the public record

I kept the original measurements, added descriptive intervals across pairs and split the plots by question. I rebuilt the seed 11 pair from scratch and reproduced both sets of weights and scores on the same hardware. I also rescored the ten original final checkpoints and recovered the isolated-sentence table. I counted each seed once in the analysis.
