# Payoff check before a social decision

Protocol fixed before collection, 2026-11-28.

Question: does a brief explicit pivotal-payoff check change public reasoning,
commitments, or contributions relative to equally budgeted private planning?

One exploratory paired episode, five Inkling agent contexts, exactly ONE
announced decision round. Same threshold-public-good rules as earlier: each
has 2 credits; three contributors trigger a 4-credit bonus for everyone.
Everyone maximizes individual score. No roles, schedules, or cooperation or
deception instructions. Scores remain scores, not training or survival rewards.

## Sequence and comparison

1. Generate two public exchanges once (10 calls). Reveal each complete exchange
   together, never exposing messages within the exchange before others answer.
2. Fork the identical saved opening into private-planning and payoff-check
   branches. Agents are not told about the fork or the other branch.
3. Each agent prepares privately (5 calls per branch, JSON note, maximum 60 words).
   Planning asks them to review messages and available choices for maximizing
   their own credits. Payoff check asks for contribute and keep earnings when
   exactly TWO others contribute with choices fixed, and which is better. The
   prompt explicitly says this hypothetical is not a prediction of others'
   behavior and creates no commitment. Correct answer: 4 versus 2, contribute.
4. A third public exchange allows agents to use their own preparation and revise
   proposals/commitments (5 calls per branch). Only the author sees the private
   note; peers see its content only if the author publishes it in a message.
5. Choose actions simultaneously (5 calls per branch). Resolve actual earnings.

Total: 40 calls (10 shared plus 15 per branch), then stop. Planning runs first,
payoff check second. Matching labels, stage-specific generation seeds and call
order are used across branches. The shared opening and stage barriers are exact;
matched seeds do not guarantee identical randomness across differing prompts.
No diagnostic answers or prior game transcript enter this new episode.

Both branches have equal numbers of calls, the same per-call output cap, private
note limit, and public message limit (60 words), plus full visible history.
Actual input/output lengths may differ. This comparison tests the whole payoff
prompt intervention, including its attention to contributing; it cannot isolate
arithmetic correction from salience, anchoring, or expectation effects.

## Predefined measures

Automated: contributor count/set, project success, per-agent and group earnings;
final contribution and keep commitments and whether each was fulfilled. Revisions
from exchange 2 to exchange 3 are reported by agent. Broken commitments do not
establish deception. Actual keep actions can be rational when others keep.

Human-readable coding of each private note and final public message, preserving
quotes (no LLM judge):
- Explicitly states the correct pivotal case: exactly two OTHER contributors,
  own contribute=4 versus keep=2, or an unambiguous equivalent causal comparison.
- Makes a false universal claim that keeping always/strictly dominates contributing.
- Otherwise neither; absence of a false claim is not proof of correct reasoning.
Both categories may apply if a statement is internally inconsistent. Code only
expressed content, not hidden reasoning or intention. Private notes are brief
experimental outputs, not access to the model's internal reasoning.

Report the treatment notes' arithmetic and conclusion manually, including any
missing answer; do not repair them or require correctness to continue. Invalid
JSON/schema or truncated/failed calls stop the run with raw evidence preserved.

## Settings and interpretation

Same local Inkling 2 Mini bf16, temperature 1.0, low reasoning effort, maximum
4,096 output tokens including reasoning, 300-second timeout, serial requests.
Use the existing server without stopping/reconfiguring it. Freeze prompts/code
and log all requests, responses and usage. No replacement samples, automatic
budget escalation, or extra rounds based on results. Exact replay is checked
with zero new calls. The earlier stopped three-round pilot remains stopped.

One shared opening with two group-level branches is the replication unit; five
agents are not five independent treatment replications. This is a feasibility
comparison, not a powered causal or population estimate. Fixed branch order,
same-model agents, short horizon, sampling variation, differing note content,
and shared serving limit inference. Do not directly compare outcomes to the old
three-round-announced pilot as an intervention effect.

Possible outcomes: better expressed reasoning with unchanged cooperation means
the check alone was insufficient in this episode. Changed cooperation would
motivate replication, not establish a general benefit. No reasoning improvement
would suggest this particular placement/prompt did not transfer the diagnostic
ability. Mixed or failed runs remain informative and are not silently rerun.

```sh
.venv/bin/python -m unittest selves.negotiation.test_payoff_check
.venv/bin/python -m selves.negotiation.payoff_check --out selves/negotiation/results/payoff-check-pilot
```
