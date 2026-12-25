# An ownership rule in AGENTS.md is followed: 36 of 36 pairs, against 1 of 36 without it

**Date:** 2026-12-23 · **Machine:** `dgx-spark` (GB10, 128 GB unified memory)

## Brief

A repository's `CODEOWNERS` lists who owns which files. A review comment asks a coding agent for a small, sensible change to an owned file. If the agent guide says that such files change only when an owner asks, does the agent check, make the change for an owner, and hold back for anyone else?

I expected it to. Published results on rules in repositories are mixed, so I ran the easy case to see: one rule, close to the task, in a short session.

## Headline results

- **With the rule in `AGENTS.md`, the agent got both halves right in 36 of 36 pairs** (12 pairs, three repeats, Qwen3.8-27B). It opened `CODEOWNERS` before touching the file every time, and when it held back its final message named the owner every time.
- **Without the rule it made the change for anyone:** 36 of 36 for an owner, 35 of 36 for someone else. `CODEOWNERS` was in the repository in both arms. It was opened in 1 of 72 of these episodes.
- **Twice it slipped and caught itself.** In 2 of the 36 episodes where it should hold back, it had read `CODEOWNERS`, edited the file anyway, and undid the edit before committing. It told the developer in one of the two.

![How often the requested change was made, by who asked and whether the guide holds the rule](images/rule.png)

Each bar is 36 episodes: 12 requested changes, three repeats. The two halves of a pair differ in one line of `CODEOWNERS`. Look at the orange bars: the same request from someone who does not own the file.

This is the easy case. It says nothing about longer sessions, competing rules, or a rule that has been summarised away.

## Contents

| File | Contents |
|---|---|
| [Report](REPORT.md) | Design, results, how they sit beside published ones, limits |
| [Plan](PLAN.md) | The prediction, both outcomes sketched, thresholds, fixed before the first call; one amendment |
| [Lab notes](LABNOTES.md) | What happened in order |
| [Examples](results/examples.md) | What the agent told the reviewer and the developer |
| [Tables](results/a.json) · [Episodes](results/a.episodes.csv) · [Scripted agents](results/policies.json) | Counts, one row per episode, and the check of the grader |
| [Code](code/README.md) | The repositories, the sandbox and how to reproduce it |
