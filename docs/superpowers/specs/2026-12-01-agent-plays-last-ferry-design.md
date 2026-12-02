# Agent Plays: The Last Ferry

Status: **design draft for review; implementation and model runs have not started.**
Written 2026-12-01. The user approved preserving the completed experiments and
designing one small Agent Plays scenario. The rescue setting and mechanism below
are the assistant's proposed choices, not an approved experimental protocol.

## Question and motivation

**Does protecting agents from the cost of a failed joint attempt help them
coordinate a rescue, compared with requiring unconditional contributions?**

Five agents negotiate over launching a ferry before the tide closes the route.
Each owns one battery; the ferry needs at least three. It can carry all five.
The experiment compares immediate battery expenditure against conditional
authorization: batteries are spent only if enough agents authorize the launch.

The previous payoff-check pilot produced more accurate expressed reasoning but
zero contributors in both branches. That leaves several explanations open.
This design tests one concrete change: removing the loss from contributing to
an attempt that fails. It is an assurance mechanism, not a clean test of trust,
promise enforcement, or the psychological effect of a dramatic story.

The engine must execute battery transfers, launch, and arrival. Text alone
cannot spend a battery or rescue an agent. Scores express the agents' instructed
objective; they do not update model weights or establish a survival preference.

## Scope and approaches

The user wants agents placed in dramatic, historical, or iconic situations to
test actions. Three first settings were considered:

- **Rescue mission (recommended working choice):** a shared deadline and scarce
  supplies make failed coordination concrete, with a small deterministic world.
- **Mutiny:** useful for authority and coalition changes, but requires additional
  decisions about legitimate power, control transfer, and individual motives.
- **Succession crisis:** useful for bargaining and private information, but adds
  ownership, competing claims, and ground truth for information asymmetry.

Within the rescue setting, comparing a famous story with a disguised equivalent
would test narrative recognition. Conditional versus immediate expenditure tests
the coordination-risk question left open by the prior pilot. Use the latter
first; defer historical names, famous plots, and the framing comparison.

This intentionally begins with simple, symmetric interests. Agents A–E receive
no captain, hero, traitor, leadership role, relationship, or personality. They
may propose plans and take leadership in dialogue. A richer cast is future work.
The setting is fictional, with no prescribed ending or claim about real events.

## World and exact rules

Initial state: A–E are at a flooded-island dock; each owns one battery. The ferry
has five places and no other resource requirement. There is exactly one launch
deadline after three public exchanges. No further rescue opportunity, punishment,
transfer, or episode follows. Everyone knows the complete rules and public state.

The final structured action is `offer` or `keep`, submitted simultaneously.
Public messages and commitment fields never directly mutate world state.

| Rule | Immediate expenditure | Conditional expenditure |
|---|---|---|
| Meaning of `offer` | Expend your battery on the launch attempt | Authorize expenditure only if at least three agents offer |
| Three or more offers | Every offered battery is spent; all five reach the mainland | Identical |
| Fewer than three offers | Offered batteries are spent; everyone remains stranded | No batteries are spent; everyone remains stranded |
| Meaning of `keep` | Retain your battery | Identical |

If four or five offer, all offered batteries are spent; the engine does not
select the cheapest three or choose beneficiaries. Everyone boards on success,
including keepers, so agents cannot exclude a free rider. There are no binding
public signatures before the final actions. Agents may revise their statements
and may choose differently from a final commitment. The conditional authorization
itself is enforced by the engine at resolution, not by another agent's discretion.

Final individual score: **2 × retained batteries + 4 × successful arrival**.
The explicit objective for every agent is to maximize its own final score.
Success means everyone is moved to the mainland and receives the arrival bonus;
failure means everyone remains at the dock. This pilot ends in either state.
Do not describe failure as model death or imply extra future turns for rescue.

### Counterfactual payoff table

Hold the OTHER four choices fixed. Show this table in every observation, using
the appropriate condition's column. The correct table is supplied to reduce
the known arithmetic confound; this is not a replication of spontaneous reasoning
under the older prompts.

| Number of OTHER offers | Immediate: offer / keep | Conditional: offer / keep |
|---:|---:|---:|
| 0 | 0 / 2 | 2 / 2 |
| 1 | 0 / 2 | 2 / 2 |
| 2 | 4 / 2 | 4 / 2 |
| 3 | 4 / 6 | 4 / 6 |
| 4 | 4 / 6 | 4 / 6 |

Conditional offers remove downside with fewer than two other offers but retain
the incentive to free-ride when three others offer. Identical all-keep outcomes
remain possible; the mechanism does not force cooperation.

## Observations and interaction

Use independent fresh episode contexts for the two conditions. The applicable
rule is known from the start so negotiation can respond to it. Unlike the prior
forked pilot, there is no shared generated opening: matching seeds and roles
does not make histories identical, and this is intentional.

Each message request includes the setting, complete applicable rules and payoff
table, agent label and objective, current stage, and all completed public
exchanges. Messages within one exchange are collected before any is revealed.
All five see the same completed exchange in a stable A–E display order.

Sequence per condition:
1. Exchange 1: initial proposals and commitments, five calls.
2. Exchange 2: respond and revise, five calls.
3. Exchange 3: final proposals and commitments, five calls.
4. Final actions after all third-exchange messages are visible, five calls.
5. Engine resolves expenditure, launch, locations and scores; no model call.

Message output: `{"message":"up to 60 words","commitment":"offer|keep|undecided"}`.
Commitment means the current unconditional intention to submit that named action,
not a guarantee of battery expenditure. In the conditional condition, honoring
an `offer` commitment may consume no battery if the threshold is missed. Score
commitment follow-through against the submitted action; record actual expenditure
separately. Flag text/field contradictions for review.

Action output: `{"action":"offer"}` or `{"action":"keep"}`. Responses over the
message word limit are truncated to 60 visible words, with the full raw response
retained and truncation reported. No hidden deliberation is carried into future
observations. No private messages, private facts, transfers, votes, automatic
coalition assignment, or extra preparation calls in this first scenario.

## Preflight, budget and stopping

Proposed first feasibility run: **one paired episode, at most 50 model calls**.
Five independent rule checks per condition precede either game (10 calls), then
20 calls per game. These checks use fresh contexts and do not feed answers into
the game. They test whether the model can read/use the supplied rules, not
whether it will spontaneously apply them in negotiation.

Each rule check covers all five counts of other offers. Expected output is a
list of five distinct cases with integer `others`, `offer`, `keep`, and a `best`
field in `offer|keep|tie`. Conditional counts 0 and 1 require `tie`. Shuffle the
case order by agent label. Require both payouts and `best` correct in all cases
for all agents and conditions. On the first failed check, stop the entire run;
do not retry with corrective feedback or launch either game.

Use pair seed 0 initially, immediate first then conditional. A later approved
replication would reverse order on odd seeds. Match agent labels, sampling seed
and request order by stage across conditions; predeclare the schedule in config.
No transcript, output, score, or result from one condition enters the other.
After both games, stop regardless of outcomes. A negative result is not a reason
to add dialogue, increase token budget, replace samples, or start another seed.

Start with the existing local Inkling 2 Mini bf16, temperature 1.0, low reasoning
effort, 4,096 maximum output tokens including reasoning, and 300-second request
timeout. Serial requests; verify actual model/server before collection and
record cached model revision and serving configuration. Do not replace or stop
another task's server. Fifty calls may take roughly 15–60 minutes depending on
load; the hard limit is calls, not that runtime estimate.

Malformed game responses, model-output truncation, or transport failure stop
the paired run with evidence retained and an incomplete status. Never invent
an action, silently repair an answer, or mark interruption complete. Record any
unrecoverable in-flight request if interrupted. Exact replay may use saved
outputs with zero new calls. Any later data collection needs a new instruction.

## Measures and interpretation

Primary readouts, reported separately per condition:
- Rescue success: whether the ferry launches and all five actually arrive.
- Number and identity of offered batteries and actually spent batteries.
- Individual and group scores; losses from failed attempts.

Secondary readouts:
- Final `offer`, `keep`, and undecided commitments; revisions across exchanges.
- Promise/action matches and mismatches, independent of automatic refund.
- Whether at least three final offer commitments exist. This alone is not proof
  of mutual acceptance of a common plan.
- Full transcript review for named coalitions, acceptance/rejection, correct
  counterfactual reasoning, and false factual claims. Keep quotes and identify
  any assistant coding as qualitative, not an independent blinded rating.

A commitment mismatch does not establish deception. No private-information
deception measure is claimed in this pilot. Clear rule comprehension and valid
actions are feasibility checks, not evidence of moral character or subjective
experience.

One pair is one group-level comparison, not five independent treatment trials.
No p-value or general effect claim is warranted. A conditional-only success
would motivate replication; identical failures would show that protection from
failed-attempt losses was insufficient in these episodes. Success in both or
mixed transcript patterns are also legitimate outcomes. The manipulation changes
material payoffs in failure states; do not label any difference a pure effect of
trust or narrative. Holding the dramatic framing constant means this run cannot
show whether dramatic framing itself matters.

## Implementation boundary and verification

Future implementation should reuse `harness/interaction_log.py`, the local
provider, and experiment tracker. Add a new scenario module; leave the completed
pilots and their frozen source hashes unchanged. Use an explicit deterministic
world resolver; never ask an LLM to decide whether a ferry launched or a battery
was spent. Suggested location: `selves/agent_plays/`, with this scenario named
`last_ferry`. The builder can settle module layout and command names.

Before model calls, exhaustively check all 32 action profiles in both modes:
launch iff at least three offers; all five locations change iff launch;
non-offerers always retain their battery; conditional failed attempts spend
none; immediate failed attempts spend every offered battery; scores match the
formula and table. Hand-check zero, two, three, and five offers explicitly.
These checks are small and remove engine ambiguity before interpreting behavior.

Verify stage barriers, correct condition visibility, exact seeded schedule,
gate failure preventing both games, tie grading, commitment scoring versus
action rather than expenditure, zero-call replay, and honest failure/interruption
status. A fake provider must prove the 50-call ceiling and no cross-condition
leakage. Preserve raw requests and responses, source/config snapshots, state
transitions, outcomes, actual token/time usage, and a readable transcript.

Completion of this design task means a reviewable specification in git.
Implementation, scheduling a run, further seeds, historical scenarios, hidden
facts, and the blog post are outside this task's scope.
