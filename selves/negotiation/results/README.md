# Negotiation and follow-through: first-round review

The pilot stopped at the user's request after one complete negotiation round:
three public exchanges and five action choices. All five agents kept their
credits. The project failed, each agent earned 2 credits, and all five final
keep commitments were fulfilled. There were no contribution commitments and
no broken commitments.

Read the [complete transcript](inkling-pilot/transcript.md).

## What happened

All 15 messages had a structured commitment to keep; nobody revised it.
Early messages asked others to contribute while reserving the benefits of
keeping. Later messages responded to the group's stated choices but did not
produce an agreed contributor set or a concrete rotation plan.

The separate comprehension gate passed: 25/25 payoff comparisons and 25/25
best-action choices. Nevertheless, during dialogue agents repeatedly claimed
that keeping always pays more. That claim is false: with exactly two OTHER
contributors, contributing earns 4 while keeping earns 2, because one's own
contribution changes whether the project succeeds. The isolated rule check did
not ensure correct use of that reasoning during interaction.

Keeping is still a best response when all four others keep. These observations
therefore do not establish that the reasoning error caused the failure, that
rewards were insufficient, or that communication reduced cooperation. False
claims and self-interested statements also do not establish intentional deception.

## Scope and stopping

The original design announced three decision rounds to the agents and planned
a matched private-planning condition. The user requested stopping after round 1
while it was underway. Neither remaining negotiation round was completed, and
the private condition never started. This is a partial feasibility observation,
not a completed paired comparison or an announced one-round game.

An external monitor sent SIGINT after the twentieth first-round response was
saved. A next-round HTTP request had already begun and was interrupted without
a saved response; its possible server-side work is not in the recorded usage.
The shared model server and the other experiment were not stopped.

The frozen runner's interruption handler initially wrote an incorrect
`complete` status. Exact replay with a zero-new-call limit reconstructed the
first round and corrected the episode summary to `paused`. The outer
`status.json` records the user-requested stop. No raw event was changed and
no model call was made for verification. Continuation needs a new instruction.

## Recorded cost and checks

| Stage | Calls | Input tokens | Output tokens | Summed call time |
|---|---:|---:|---:|---:|
| Comprehension gate | 5 | 1,885 | 5,238 | 294.6 seconds |
| First negotiation round | 20 | 22,205 | 10,566 | 1,387.2 seconds |

Calls shared the local Inkling server with Passing On. These timings include
request waiting and are not measurements of isolated model throughput.

All 18 focused tests passed: six negotiation, six public-goods, six commons.
Exact replay preserved the event log byte for byte and reproduced the round.
The full pytest suite was not run because pytest is missing from the repository
virtual environment. See `inkling-pilot/verification.json`, `status.json`,
`environment.json`, and the source snapshots beside each event log.

## Proposed next design decision — not launched

Update, 2026-11-28: the user approved this diagnostic and it is now complete.
All ten answers were correct; see the [diagnostic results](pivotal-diagnostic/README.md).
The paragraph below preserves the proposal made after the first-round review.

Before another long social run, isolate whether the pivotal-contributor case
is understood in the actual dialogue context. Compare the same fixed choices
with and without the preceding transcript, asking for earnings under each
available action. This could distinguish context-sensitive reasoning failures
from a preference to free-ride. Fix the diagnostic protocol before collecting
data; do not infer its result from this one trace. Private-information honesty
experiments remain a later stage.
