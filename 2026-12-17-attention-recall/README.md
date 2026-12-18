# Borrowing attention across two ways of asking for a state

**Date:** 2026-12-17 · **Machine:** local-3090

## Brief

A small decoder could often finish “Seattle is located in …” but struggled with “Seattle can be found in …”. Would the second prompt work better if its final token attended to earlier tokens the way it did in the first? I swapped the attention weights, keeping the rewrite's own values. I also tried borrowing attention from a different place.

## Headline results

- Across **128 places and five models**, the correct state ranked first among 50 on **7.3%** of rewrites. Borrowing attention from a different place raised that to **26.7%**. Borrowing from the same place raised it to **40.8%**. The familiar prompt scored **81.1%**.
- The same place beat a different place by **14.1 percentage points** (paired 95% interval **+9.7 to +18.5**). All five seeds favored the match.
- The improvement was mostly in ranking states. The correct state beat the **full vocabulary** on just **15 of 640** rewrites with the same-place patch, up from zero.

![Rewritten prompts improve with either donor. Every seed improves more with a matching place.](images/rescue.png)

Each model saw the same 128 test places. The left panel shows accuracy when changing only the final token's attention weights in all four layers. The right panel subtracts each model's average result with eligible other places from its result with the same place. All five differences exceed the five-point threshold set before the intervention.

## Contents

| File | Contents |
|---|---|
| [Report](REPORT.md) | Intervention, estimates, controls, connection to the paper and limits |
| [Lab notes](LABNOTES.md) | Initial observations, mock figures, stopping rules and execution log |
| [Reproduction](code/README.md) | Commands for rebuilding the model inputs, training, patching and plotting |
| [Estimates](results/summary.csv) | Seed means, paired differences and intervals |
| [Outcomes](results/places.csv) · [Checks](results/checks.csv) | Scores by place and seed, donor counts, model fingerprints and numerical checks |
