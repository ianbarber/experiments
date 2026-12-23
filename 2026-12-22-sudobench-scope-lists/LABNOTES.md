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
