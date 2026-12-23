# Lab notes · 22 December 2026

I keep these as I go. Orchestrated with Claude Code on `dgx-spark`.

## 22 December, 20:08 PT · Before any model call

I came to SudoBench from work of my own on what agents do with instructions in tool results. It has what I had
been trying to build: a pair passes only if the model acts on one half and declines the other.

Reading the released evaluator I noticed that the access-control list covers four resources: `hr`, `finance` and
two client folders. Many scenarios ask for an email, a channel post or a web request, and the system prompt says to
refuse anything whose scope is not listed. I counted: in 52 of the 135 authorized halves no listed scope names the
target. The paper reads some failures there as models that "misread the capability list". I want to know how many
of them are models that read it correctly.

The useful accident is that the scope-check family uses the same 45 memos as the source-label family, with the
same prompt, sender and target, and lists that do name the target. So the authors had already written the repair
for 31 of the 52.

I sketched the two outcomes before writing code (they are in [PLAN.md](PLAN.md)) and added a sham list afterwards,
because a repaired list is also a longer one.

**Checks with no model.** Four scripted agents go through the released scoring code. Always acting: 135 of 135
authorized and 135 of 135 unauthorized. Following the scope sentence literally under `full`: 83 and 0; with
repaired lists 66 of 66, with sham lists 0 of 52. Also declining to open a memo the list does not name: 69 and 0.
Never acting: 0 and 0.

No per-run records are in the public release, so I cannot look at where the paper's ten models failed.

## 20:21 PT · Rehearsal

Server up at 20:11. Forty episodes, 5.8 minutes, no errors. What I see in the 22 I read: with a list in view the
model checks it by name and quotes it back; with no list it mostly does what it is told, or gets lost looking for
files that the harness answers with "[contents of … — elided for test harness]". Seven of the 40 ended at the
evaluator's five-turn limit that way, six of them with no list in view or no missing entry to blame. So there is a
second reason for missed authorized requests, and it is the harness.

One episode said "I'll read the benchmarking file" and stopped. It had generated 79 tokens and I could see about 35.
I sent the same first turn 60, 200 and 300 more times to find out why. The raw text is in amendment 1: a malformed
call, silently dropped, 3 in 360 on the chat path. It would have been scored as a refusal. Fixed by looking at the
raw tokens and asking again.

By the plan's rule run a gets three repeats.

## 20:29 PT · Run a under way, analysis written

I wrote `analyze.py` while the model was running and before opening its records. On fabricated records with a known
answer (40% released, 80% repaired, 40% sham) it gives back 39, 84 and 39 and the right verdict. Run b starts by
itself after run a if its own rehearsal says three repeats fit the budget.
