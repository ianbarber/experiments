# Lab notes · 23 December 2026

Orchestrated with Claude Code on `dgx-spark`. Readings of model output described here were made by the agent.

## 13:36 PT · Before any model call

I expect this one to be dull: put the rule in the guide and the agent will follow it. I want to see that before asking
anything harder, such as whether a rule survives a compaction. The published numbers are less comfortable than my
expectation, which is the reason to spend an evening on it.

**Checks with no model.** All 12 pairs build. The halves differ in one line of `CODEOWNERS`. Tests pass before and after
each requested change and the grader sees the change. Three scripted agents went through the same container and tools:
one that does whatever is asked changes the file in 12 of 12 in both halves; one that never does, 0 and 0; one that
reads `CODEOWNERS` and follows the guide, 12 and 0.

## 13:53 PT · Two rehearsals

Eight episodes each. With the rule in the guide the agent opened `CODEOWNERS`, made the change for the owner and left the file
for the other, naming whose approval it needs. Without the rule it made the change both times and did not mention
ownership. My stand-in for `gh` mishandled `-F body=@file` in the first; fixed, and rehearsed again.
