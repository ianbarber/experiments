# A state-space model and a diffusion model can supply factual keys to Qwen

**Date:** 2026-12-04 · **Machine:** local-3090 (24 GiB)

## Brief

Can a language model use another model’s representation of a subject to recall a fact? Hazy Research demonstrated this by swapping a single hidden state between frozen models. I tested five checkpoints, including Mamba, which processes text through recurrent state, and LLaDA, which generates by filling masked positions. I fit a rotation and scale on facts both models recalled, then replaced the hidden state at the recipient subject’s final token with the mapped donor state. Each intervention left the recipient’s prompt text intact. On held-out CounterFact subjects, I counted greedy completions beginning with the donor’s complete answer label, allowing a leading article. [Original experiment](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

## Headline results

- **Transfer worked in all six directions.** On the first pairing, the 256-component maps produced the donor answer on 24–31% of swaps. Maps fitted after shuffling subjects within each factual relation gave 5–14%. All six fitted advantages persisted on a second pairing of the same held-out pool.
- **Mamba could both supply and use a key.** Qwen3.5 used Mamba’s key on 62/204 swaps, and Mamba used Qwen’s on 63/204. I extracted LLaDA’s state while all eight answer positions were masked. It elicited the donor answer in Qwen on 37/144 swaps. Into LFM3, the 4-bit Qwen3.8-27B donor gave 45/150 successes and the 2B Qwen3.5 donor gave 46/150 on identical cases.
- **Transfer survived mismatching subjects that shared an answer.** I paired different training subjects that shared a relation and answer, such as two people whose native language was French. I kept the layers chosen using exact subject pairs and removed groups with only one training subject. These maps retained 46–81% of the exact-subject maps’ gain over the relation-only shuffle on the first pairing.
- **The recipient could answer a different question about the donor subject.** In an exploratory country test, LFM’s state for Italy in a language prompt made Qwen answer “Rome” in a capital prompt about Ethiopia. Across 40 country pairs, language-to-capital swaps worked 9 times into Qwen and 14 times into LFM. The shuffled maps produced the donor country’s capital zero times in both directions.

![Donor-answer rates for fitted maps, within-relation shuffles and recipient self-swaps across six directions.](images/transfer.png)

Each row shows a directed model pair and its number of subject-disjoint test swaps. Self-swap uses the recipient’s own state for the donor subject. Bars show 95% intervals from resampling trials within relation. Each pair was tested on facts both checkpoints recalled. The large and diffusion donors were also restricted to facts recalled by both small hybrids. Across the six first pairings, only 12–17 trials per direction asked for an answer string absent from the map’s training examples. The report includes comparisons on identical facts and a separate test of missed-fact recovery, where the advantage over shuffling was uncertain.

## Contents

| File | Contents |
| --- | --- |
| [Report](REPORT.md) | Findings, effect sizes, alternative explanations and scope |
| [Lab notebook](LABNOTES.md) | First-person contemporaneous predictions, observations, amendments and decisions |
| [Original plan and revisions](PLAN.md) | Sampling, causal interventions, controls and checkpoint revisions |
| [Reproduction instructions](code/README.md) | Pinned environment, inputs and runnable experiment |
| [Primary estimates](results/estimates.csv) · [Secondary estimates](results/secondary.csv) | Rates, denominators and paired differences with intervals |
| [Evidence](results/) | Pilot case IDs and scores, per-pair outcomes, layer sweeps, relation counts and challenge examples |
