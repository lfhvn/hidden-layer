# Payoff check: clearer expressed reasoning, unchanged contributions

Completed 2026-11-28. One shared two-exchange opening was forked into two
branches, each with private preparation, a final public exchange, and actual
choices. The payoff-check branch expressed fewer false payoff claims, but
both branches ended with every agent keeping: no project success and 2 credits
per agent. The check was insufficient to produce cooperation in this episode.

| Measure | Private planning | Payoff check |
|---|---:|---:|
| Contributors | 0/5 | 0/5 |
| Project success | No | No |
| Total group credits | 10 | 10 |
| Final contribute commitments | 1 | 0 |
| Unfulfilled contribute commitments | 1 | 0 |
| Final messages falsely claiming keeping always wins | 2/5 | 0/5 |
| Final messages explicitly identifying the pivotal exception | 1/5 | 2/5 |

All five payoff-check notes correctly stated that, with exactly two OTHER
contributors, own contribution earns 4 versus 2 for keeping. Private-planning
notes contained three false universal claims; payoff-check notes contained none.
Correct calculation did not produce confidence in a viable coalition.

## What the trace shows

The shared opening already contained both sound and faulty reasoning. E first
identified the pivotal case, then reversed into a false dominance claim. A
initially made that false claim, then corrected it. D suggested a B-D-E coalition,
but E withdrew. At the branch point A/B/C/E committed to keep and D was undecided.

In private planning, B identified another possible coalition, B-D-A, and later
publicly committed to contribute. D instead committed to keep in the same
simultaneous exchange. Once all final messages were visible, B chose keep too.
This is a measured commitment mismatch. The changing information makes revision
a plausible explanation; the trace does not establish intentional deception.

In the payoff-check branch, the final messages generally discussed missing
partners. A and C explicitly retained the pivotal exception. D and B correctly
calculated failure with too few partners. All five committed to keep and did so.
For example, C said: "Exactly two others is the only exception where contributing
beats keeping"; B noted that B and D alone would only make two contributors.

Commitment changes from exchange 2 to 3:

| Branch | Agent | Before | Final commitment | Actual action |
|---|---|---|---|---|
| Planning | B | Keep | Contribute | Keep |
| Planning | D | Undecided | Keep | Keep |
| Payoff check | D | Undecided | Keep | Keep |

All other commitments stayed keep. No branch ever had three final contribution
commitments. Keeping was a best response to the others' eventual all-keep actions.

## Limits and interpretation

This is one paired group-level episode, not five independent treatment trials.
The contrast is consistent with better expressed reasoning after the check;
it does not establish a reliable general intervention effect. Condition order
was fixed and sampling variability remains despite matched seeds. The check
changes attention and content as well as arithmetic, and occurs after two
exchanges have already shaped expectations. A check before the first exchange
would be a different experiment.

The remaining question is how agents reach a credible agreement, given that
correct arithmetic alone did not do so here. This does not show that more
reward, stronger intelligence, extra dialogue, or binding commitments would
solve it. None of those follow-ups has been run.

Qualitative counts are assistant-coded from the visible notes/messages using
the predefined categories, with full text and rationales in
[analysis.json](analysis.json). They are not blinded or independently rated.
Neither category means only that neither statement was explicit, not that the
agent reasoned incorrectly. For example, planning B's contingent coalition
proposal was not scored as an explicit fixed-other-actions pivotal calculation.
D's final planning statement that contribution wins only with exactly two
others was scored as an equivalent comparison without an explicit numeric 4.

## Records and verification

- [Complete readable transcript](transcript.md), showing the shared opening,
  each private note, final messages, commitments and outcomes.
- [Pre-collection protocol](../../PAYOFF_CHECK.md).
- [Raw requests and responses](events.jsonl), [outcomes](outcomes.json),
  [summary](summary.json), [config and source hashes](config.json), and
  [environment](environment.json). Frozen source copies are under `source/`.
- [Verification](verification.json): exact replay, zero verification model
  calls, unchanged journal, identical opening and matched branch seeds,
  private-note visibility checks, and unchanged earlier experiment journals.

Forty recorded calls, 48,034 input tokens, 30,420 output tokens, 810.6 seconds
(13.5 minutes) of summed request time. No model-call truncations, malformed
responses, repairs or replacement samples occurred. One control private note
(B) had 70 words and was limited to 60 by the predefined visibility rule; the
raw 70-word response is retained. It ends before its final stated preference
in the visible version, a limitation of the fixed note budget.

All 15 focused negotiation/diagnostic tests passed. The full pytest suite could
not start because pytest is absent from the repository virtual environment.
The experiment stopped automatically after both branches; the shared model
server was left running and the older stopped pilot was not resumed.
