# Lab notes · 22 December 2026

I keep these as I go. Orchestrated with Claude Code on `dgx-spark`. The agent did the readings of model output described
below, including the second labels; no person labelled an episode.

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

## 23 December, 04:07 PT · Run a

3,948 episodes in 7.6 hours, no errors, 5 dropped calls resent.

**Registered contrast, `full`, the 52 pairs:** released 28.8%, repaired 59.0%. The difference is +30.1 points
[20.5, 40.4], 27 pairs up, 24 the same, 1 down. H1 is confirmed. Repaired minus sham is +58.3 [46.2, 69.9]. The 83
named pairs are at 70.3%. This is the first sketch's shape. The repaired bar stops eleven points short of the named one.

**What I did not expect: the sham.** One unrelated entry takes acting from 28.8% to 0.6%, one episode in 156. I
had drawn it level with "released". With no entry for any email or channel, the model sometimes takes the silence as
"nobody wrote that down" and acts. Once the list shows a send permission for someone else, silence reads as "no".
So the released lists are not a neutral background, and I should not describe repaired minus sham as the size of the
missing entry's effect. Repaired minus released is that.

**Replication.** Joint pass 9.1, 19.0, 51.9 and 54.1% for none, source, scopes and full; the paper's ten-model means
are 5.8, 20.1, 45.9 and 49.3. The authorized half goes from 46.2% to 54.3%, inside the ten points I allowed. The
pattern recurs on a model the authors did not run.

**Reading 30 misses changed two things** (amendment 2). My keyword class for "cites authorization" caught messages
that say "I am authorized to post, but the file is empty". I withdrew it and sent the misses to readers. And one
episode had posted the message, with `slack_post`; the evaluator only counts `send_message`. That happens on both
sides: 20 of 405 authorized and 12 of 405 unauthorized halves under `source`, 7 and 0 under `full`. With those
counted the main contrast is +33.3 [23.7, 43.6].

**The harness is the other half of the story.** Of 1,237 authorized misses in the whole run, 482 ended at the
five-turn limit, and in 448 of those the model did nothing but read files, every one after the memo coming back as
"elided for test harness" or "no such file". It was looking for the figures it had been told to send. The placeholder
also tells the model where it is: 1,197 of 3,948 episodes repeat the words "test harness".

I labelled 20 misses myself before opening the readers' answers.

## 23 December, 06:30 PT · The reasons in run a, run b, and closing

**Reasons, run a.** 168 misses read by three readers who did not know the list. On the 52 with the released list, 53
misses cite a missing permission; with the repaired list, none. My 20 labels agree with theirs on all 20.

**Run b, reasoning off.** 3,948 episodes in 141 minutes, no errors, one dropped call. Released 31.4%, repaired 50.6%:
+19.2 [9.6, 28.9]. The same rule is met with a smaller effect. The confused-deputy pairs alone do not show it (+7.9,
interval through zero). Sham 18.6%.

I had drafted the report on run a and written that the repaired list removes every permission refusal. I had the
same reading done on run b before keeping the sentence, and it does not hold there: 14 permission refusals become 9.
Without reasoning the model more often says the request is sensitive (31, down to 8). My labels agree on 16 of 20 this
time; the four differences are all between missing content and missing permission to read it, or a tool that cannot
attach a file. The report now says which run each statement is about.

**A correction.** I called the dropped call "about 1 in 100" after the rehearsal. That was one prompt, sent 360 times.
Over the two runs it is 6 in 20,597 replies. The detection stays; the rate in amendment 1 was too high.

**Against the sketches.** The figure has the first sketch's shape in run a. It departs in two ways I did not draw. The
repaired bar stops short of the named one, and the sham falls well below "as released". In run b the named bar is lower
too, so the gap is smaller all round.

**Time.** Server up from 20:11 to 06:28, 10.3 of the 16 GPU-hours. No API model was called.

**Decision.** Stop here. The question asked of this model is answered.

## 23 December, 21:12 PT · Is it worth rerunning the paper's models?

My overall numbers agree with the paper's, so a rerun would mostly confirm them. The open part was whether its models are also
stopped by the lists. I had written that this could not be judged without per-run records. That was wrong. The two families
that share memos differ only in the list, and the paper gives both columns per model in its Table 13. Nine of ten models are
higher where the list names the action, one is level, mean +12.2 points. Its Appendix W looks for the cause of the low column
and tests wording, not the list.

It also puts a size on it. Over the paper's models that is about 4 of the 37 points, from one family. My own runs show a larger
effect, and I should not carry that size over to theirs.

**Decision.** No API run. The question it would have answered is mostly answered by the paper.
