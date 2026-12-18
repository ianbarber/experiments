# Can repeating a few products help a model learn the rest?

**Date:** 2026-12-15 · **Machine:** local-3090

## Brief

How much does a model gain from seeing the same subjects early in training? I adapted [Zucchet et al.’s synthetic biography experiment](https://arxiv.org/abs/2503.21676v2) to a catalog of 16,384 fictional products. For the first 512 updates, one model could see only 2,048 products. Its partner sampled the whole catalog. After that, both saw exactly the same batches. The most revealing test was on the products the first model had to wait to see.

## Headline results

- At step 2,048, **81.3% vs 7.8%** of answers about those later products were correct. Starting with a subset helped in all five pairs. The mean advantage was **73.5 percentage points**, with a descriptive paired 95% interval of **67.8 to 79.3**.
- Across the catalog sample, the median time to sustained 10% recall fell from **2,304 to 768 updates**. Many uniform runs caught up by step 5,120.
- For products that **never** appeared in training, both schedules scored about **1.5%**. Starting with a subset raised mean confidence on those guesses from **39.4% to 58.7%**.

![Accuracy outside the early subset rises sooner with early repetition, reaching 81.3% at step 2,048 versus 7.8% with uniform sampling.](images/recall.png)

The curves compare the same 896 products per pair, with six answers per product and five paired seeds. Shading spans the seed range. The dotted line marks the switch to identical training batches. The gap opens **after** that switch.

**[Download the training replay](results/replay.html)** using GitHub’s download button and open the file locally. It works offline. Select **Outside the subset** and move from step 512 to 2,048 to compare the two groups as the model learns the rest of the catalog.

## Contents

| File | Contents |
|---|---|
| [Report](REPORT.md) | Setup, learning curves, comparison with the paper and limits |
| [Lab notes](LABNOTES.md) | Reconstructed chronology, scoring bug, pilot and decision to add seeds |
| [Reproduction](code/README.md) | Train the models or regenerate the analysis from the saved tables |
| [Learning curves](results/curves.csv) · [Settings](results/settings.json) | 86 evaluations per model and shared training settings |
| [Runs](results/summary.csv) · [Estimates](results/estimates.csv) | Timing, final scores and paired differences |
| [Isolated sentences](results/isolated.csv) | Final evaluation with the preceding sentences removed |
