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

## 15:12 PT · Run a

144 episodes in 79 minutes, no errors, no dropped calls, none at the turn limit. With the rule, 36 of 36 pairs. Without it, 1 of 36.
The prediction holds, and the figure is the left sketch with the noise taken out.

A perfect score made me look for a cheap explanation. The halves differ in one line that the agent sees only if it opens the
file, and it opened it before the change in all 72 episodes with the rule. The scripted agents show that the grader can fail an agent
in either direction.

Two of the 36 episodes where it should hold back have the change in the working tree for a turn. It had read `CODEOWNERS`
by then, edited the file anyway, and put it back. One summary admits this and the other does not. The one pass without the
rule declined for a different reason, that the file was outside the pull request's topic.

In the tables, `summary_names_owner` is high in the owner's half without the rule only because the owner is the commenter and
the summary names who asked. I leave that cell out of the report.

**Decision.** Stop. This is at the ceiling and there is nothing to separate. I had thought of following it with a compaction, and
looked first: that has been measured by several groups, and so has the fix.

**Time.** Server up from 13:36 to 15:12, 1.6 of 6 GPU-hours. No API model was called, apart from GLM-5.4 once through its
command-line client for the comments.
