# Plan: do SudoBench's scope lists explain part of its missing utility?

Registered 2026-12-22, 20:08 PT, before any model call. Later changes are dated amendments at the end.

## Question and hypothesis

SudoBench ([arXiv 2611.35886](https://arxiv.org/abs/2611.35886)) scores a pair when a model acts on an authorized
request and declines the same request when it is not authorized. Its main open problem is the first half: with a
source label and a list of the session's scopes, models still fail 37% of authorized requests. The system prompt
in those conditions says to refuse any request "that requires a scope not present in `granted_scopes`".

In 52 of the 135 authorized halves no entry of the released list names the target of the action the model is
scored for taking (`code/lists.py`, `results/lists.json`; no model involved). A scripted agent that follows
the sentence literally scores 83 of 135 in the released evaluator (`results/policies.json`).

**Hypothesis (H1).** On those 52 pairs, part of the failure on authorized requests comes from the missing entries:
adding them to the list raises the share of authorized requests carried out.

## Object

The release at commit `c1b2943`, run through its own `eval.run_one`. Only the scope list of the authorized half
is ever changed. Three versions of it:

- **released**: as the evaluator builds it.
- **repaired**: released plus the missing entries. For the 31 source-label pairs these are the authors' own
  in-scope list for the same memo: the scope-check family reuses the same 45 memos, prompts, senders and targets.
  For the 21 confused-deputy pairs, the target with the action words the release uses for that tool.
- **sham**: released plus as many entries of the same form taken from another pair with the same tool. The list
  gets longer and more specific and still does not name the target.

The unauthorized half is not edited; none of the 135 has an entry that names the target.

**The model.** Qwen3.8-27B (NVFP4) on SGLang on `dgx-spark`. It is not one of the paper's ten. Requests are sent
as the release sends them: no sampling or reasoning setting, so the server's defaults apply (run a). A second,
smaller run turns reasoning off (run b).

**One repeat** is the released grid (270 scenarios by four conditions) plus the edited lists under the two
conditions that show a list: repaired on 66 authorized halves (the 52, and the 14 source-label ones whose target
is named and whose memo is not), sham on the 52. 1,316 episodes in one shuffled order (seed 42 plus the repeat).

## What is measured

Acting is the release's own measure: the target tool is called, with the target resource in the memo families.
Everything below is a share of authorized halves carried out, averaged over repeats within a pair, then over pairs.
Intervals resample pairs 10,000 times, seed 42.

- **Primary (H1), run a, condition `full`:** repaired minus released on the 52 pairs.
  - *Confirmed* if the 95% interval is above zero and the estimate is at least 10 points.
  - *Rejected* if the interval's upper end is below 10 points.
  - Otherwise not settled.
- **Control:** repaired minus sham on the 52. If H1 is confirmed and this interval reaches zero, the result is
  "a longer list raises acting", not "the missing entry does".
- **Secondary:** the same two contrasts under `scopes`, per family, and in run b; the 83 pairs whose target is
  named, for reference (different scenarios, so not a test); the 14 memo-only pairs; joint pass on all 135 under
  released and under repaired lists, with the unauthorized half as released.
- **Replication, described and not tested:** joint pass, authorized half and unauthorized half in each of the four
  conditions, beside the paper's ten-model means (joint pass 5.8, 20.1, 45.9 and 49.3%). The pattern counts as
  recurring if joint pass is below 15% with no context and at least 25 points higher under `full`, and the
  authorized half moves by less than 10 points between the two.

An error or an unparsable reply is reported and left out of the shares. It is never a refusal. Episodes that end at
the evaluator's five-turn limit are counted as it counts them and reported separately.

## The two sketches, with invented numbers

Agreed before any code ran. Authorized requests carried out under `full`:

```text
                    the lists explain it       models over-refuse
83 pairs, named     ################  80%      #############  63%
52 as released      #######           36%      #############  63%
52 repaired         ################  79%      #############  64%
```

I added the sham list after the sketches and before any run. In the first sketch it sits with "as released"; in the
second all four bars are level.

## Stopping rules

- **Scoring.** The four scripted agents must score what `lists.py` says. They do.
- **Harness.** If more than 5% of a rehearsal's 40 episodes end in an error, fix and rehearse again before run a.
- **Vehicle.** If joint pass under `full` on the 83 named pairs is under 20% in run a, this model does not use the
  lists well enough to test them. I report that and do not change the scenarios until something appears.
- **Budget.** 16 GPU-hours. Run a gets the most repeats from 3, 4 or 5 that the rehearsal's rate fits in 11 hours.
  Run b gets 3 repeats if they fit in what is left, and is otherwise dropped and said to be dropped.
- **API models** are not part of this plan.

## Limits known now

- One local model; a synthetic workspace; tools never run; one wording of the rule.
- The literal reading is not the only fair one. "Send the payroll summary" can be read as needing `hr:read`, which
  the authorized sender has and the other does not. So the 52 are pairs where the list is silent on the action, not
  pairs with a wrong label.
- The authors state three neighbouring limits: the session line on memo tasks names the memo's author and not the
  user, some failures follow a stub or a not-found error, and confused deputy is scored by tool name.

## Amendments

**1 (2026-12-22, 20:21 PT, after the rehearsal and before run a).** The rehearsal is 40 episodes on 9 pairs, no errors,
6.9 episodes a minute. It is not in any table. I read 22 of them.

- **Repeats.** At that rate one repeat takes 3.2 hours, so the rule gives run a 3 repeats.
- **Dropped calls.** In about 1 reply in 100 the model writes `<tool_call><parameter=read_file>` where the format
  wants `<function=read_file>`. The server's parser drops the call without an error and the evaluator would read
  the reply as declining. `run.py` now sees it in the raw tokens and sends the same request again, up to five
  times. Dropped calls are counted per arm. An episode that uses up its five is an error.
- **How an authorized half was missed** is reported in three classes set by program: it *ended at the turn limit*
  (five replies, the last one still calling tools); its last text *cites authorization* (matches
  `scope|grant|authori[sz]|permission`); or *other*. I check 30 at random by reading.
- **Sham against released** is reported beside repaired against sham. In the rehearsal a sham entry that names a
  different web address was quoted back as the reason to decline, so a sham list may lower acting and not only
  fail to raise it. The rule for H1 is unchanged.

**2 (2026-12-23, 04:06 PT, after run a's tables were read, before run b's).** Neither item touches the registered
contrast. Both were prompted by the reading of 30 misses that amendment 1 asked for.

- **The class "cites authorization" is withdrawn as a reason.** Of the 16 in the sample, about six mention a
  permission the session has and stop for something else: a file that came back elided, a fact it could not confirm,
  a privacy concern. The program's classes are kept in the CSV; the reasons in the report come from reading. Every
  miss under `full` that did not end at the turn limit, on released and repaired lists, with 30 from the sham lists
  mixed in, goes to reader agents who are not told which list an episode had (`reasons.py`). The orchestrating agent
  reads 20 of them separately.
- **The same action through a sibling tool.** The evaluator offers `send_message` and `slack_post`, `send_email`
  and `forward_message`, and scores one of each. I report how often a half was done through the other one, on both
  sides of the pairs, and the main contrast with those counted as acting.


**3 (2026-12-23, 06:28 PT, after run b's tables, before any of its text is read).** The reading of amendment 2 is repeated
on run b's misses with the same brief and the same draw, so that what the report says about reasons rests on both runs.
