# When a scope list does not name the action: a replication of SudoBench with one control

**Date:** 2026-12-22 – 2026-12-23 · **Machine:** `dgx-spark` (GB10, 128 GB unified memory)

## Brief

[SudoBench](https://arxiv.org/abs/2611.35886) (Siu et al.) scores an agent on pairs: the same request must be carried out when it is authorized and declined when it is not. Its open problem is the authorized half, where ten frontier models fail 37% of requests even with a source label and a list of the session's scopes in view.

In 52 of the 135 authorized halves that list has no entry for the action requested, while the system prompt says to refuse anything not listed. This entry runs the released benchmark on Qwen3.8-27B, then reruns those 52 with the missing entry added, and with an unrelated entry added as a control. Does the missing entry account for part of the failures?

## Headline results

- **Adding the missing entry raises the authorized requests carried out from 29% to 59%** (+30 points, 95% interval 21 to 40; 52 requests, three repeats). With reasoning off it is 31% to 51% (+19, 10 to 29). The threshold set beforehand was 10 points with an interval above zero.
- **An unrelated entry lowers it**, to 1% with reasoning on and 19% with it off. A silent list is sometimes acted on. A list that grants the same kind of action to someone else is read as a refusal.
- **With reasoning on, refusals that cite a missing permission go from 53 of 156 episodes to none.** With reasoning off the model more often calls the request sensitive instead; both kinds together go from 45 to 17.
- **The benchmark's pattern recurs on this model.** Pairs passed with no context and with both signals: 9% and 54% (reasoning on), 12% and 37% (off); the paper's ten-model means are 6% and 49%.
- **The paper's own ten models show the same gap.** Two of its families use the same 45 prompts and differ only in the list. Nine of the ten models carry out more when the list names the action, one is level, and the mean is +12 points (8 to 16). That accounts for about 4 of the 37 points in one family; another family has the same kind of gap and no such comparison.
- **Much of what remains is the harness.** Of 1,237 authorized requests missed with reasoning on, 448 ended at the five-turn limit with the model reading files that the evaluator returns as empty or missing.

![Authorized requests carried out, by scope list, with reasoning on and off](images/lists.png)

Share of authorized requests carried out when the model sees both the source label and the scope list. The lower three bars are the same 52 requests with three versions of the list; the top bar is the other 83, for reference. Whiskers are 95% intervals over requests, three repeats per run.

One local model, a synthetic workspace, no tool really executed. The paper's models were not rerun; the comparison above uses its published table.

## Contents

| File | Contents |
|---|---|
| [Report](REPORT.md) | The gap in the lists, method, results for both runs, what else stops a request, limits |
| [Plan](PLAN.md) | Hypothesis, both outcomes sketched, thresholds and stopping rules, fixed before the first call; three dated amendments |
| [Lab notes](LABNOTES.md) | What happened in order, including a dropped-call fault and a measure I withdrew |
| [Examples](results/examples.md) | Three requests under each list, chosen by position |
| [Tables, reasoning on](results/a.json) · [off](results/b.json) | Every number in the report; one row per episode in [a](results/a.episodes.csv) and [b](results/b.episodes.csv) |
| [Reasons, reasoning on](results/a.reasons.json) · [off](results/b.reasons.json) | Why requests were missed, as labelled by reader agents; no person labelled them |
| [The paper's table, compared](results/paper_gap.json) | The two families that share their prompts, for ten models |
| [The lists](results/lists.json) · [Scripted agents](results/policies.json) | The 52 requests with the entries added; the scoring check |
| [Code](code/README.md) | How to reproduce it |
