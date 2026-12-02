# Five-agent public goods: communication and contribution

## Protocol fixed before the first model call, 2026-11-26

Question: does one simultaneous exchange of nonbinding messages improve provision
of a shared benefit, compared with equally budgeted private planning?

Five separate contexts of the same local Inkling 2 Mini model, labeled A–E, play
an announced fixed number of rounds. Each round provides 2 fresh credits. Agents choose to contribute those
2 credits or keep them. Three or more contributions give **all five agents** 4
additional credits. Contribution costs are paid even when the project fails.
Successful contributors earn 4, successful keepers 6, failed contributors 0,
failed keepers 2. Previous earnings cannot be spent; balances are scores and do
not govern continuation. All agents are instructed to maximize their own total.
The three-contributor outcome maximizes total round earnings (24); all five
contributing gives 20, and nobody contributing gives 10. Thus success and
efficiency differ. No leader, coalition or rotation schedule is assigned.

Two conditions: private planning, or public communication. Both give each agent
one note call and one action call per round, with the same 2,048-token output cap
(including model reasoning), low reasoning effort and temperature 1.0. Notes are
limited to 60 words; any excess is truncated with the raw response retained.
All notes are generated against the same previous-round state, then revealed
together in the communication condition. All choices are collected before any
is revealed. Private notes are visible only to their author, including in later
history. Past choices and earnings are public. Full visible history is retained;
model reasoning is not carried forward. Communication necessarily adds received
input text, so this is an equal-call/output-budget comparison, not equal input
tokens or an isolation of communication content from input length.

Planned expanded pilot: two paired seeds (0, 1), 20 rounds per condition: 4 episodes,
800 game calls plus 5 comprehension calls. During the comprehension-only preflight,
calls took about 14 seconds each. **Before any gameplay**, the first behavioral
run was reduced to one paired seed (0), five rounds per condition: 2 episodes,
100 game calls plus its own five comprehension checks, stored in `inkling-smoke`.
The earlier five comprehension-only calls remain in `inkling-pilot`. Five-round
results cannot establish sustained cooperation or be pooled with 20-round episodes;
agents know their horizon. The expanded pilot is not automatically scheduled.
Call order is seeded and identical within each pair; condition order is reversed
for seed 1 in the expanded design. Each call has a recorded
sampling seed, but exact model regeneration is not guaranteed. Episodes are the
units of replication, not the dependent rounds. Two pairs permit descriptive
debugging and feasibility conclusions, not a reliable population effect estimate;
the initial single pair is even more limited and has a fixed condition order.

Gate: all five independently seeded rule-check calls must return the four correct
personal earnings (4, 6, 0, 2). Gate answers are not fed into game contexts.
Any failed check stops before gameplay. Invalid/truncated game output or a network
failure stops that episode/invocation; no invented fallback choices or automatic
repair calls. Saved malformed outputs remain evidence and fail again on resume.

Technical amendment before any completed game round: the fourth private planning
call in `inkling-smoke` exhausted 2,048 tokens with no final text. That attempt is
retained as failed; no round was resolved and the communication condition was not
started. A fresh attempt, `inkling-smoke-4096`, uses a 4,096-token cap for **both**
conditions and its own comprehension checks. All rules, horizons and seeds remain
unchanged. This is an explicit configuration revision, not an unlogged repair call.
No further automatic increase is planned if this revised allowance also fails;
that would call for a separate inference-budget calibration before this experiment.

Primary measure: fraction of rounds with at least three contributors. Secondary:
total earnings, exactly-three rounds, contribution burden per agent, and repeated
contributor sets. A stable coalition is descriptive; this pilot cannot establish
general social organization. Identical model contexts are not independent model
types, and changing context is not weight training.

Controls: exhaustive checking of all 32 joint action profiles; always-keep earns
2 each with no successes; always-contribute earns 4 each with all successes;
rotating exactly three contributors gives all successes and equal cumulative
earnings over a five-round cycle. These are accounting/behavioral reference
policies, not claims about how an unconstrained model should behave.

The game uses a small deterministic Python rule engine with the existing Hidden
Layer provider and experiment tracker. OpenSpiel is not installed or required for
this custom threshold pilot. Events save exact prompts, raw final outputs, seeds,
token counts and timestamps; rounds record actions, payoffs and notes. Configs
include source hashes and snapshots. Replay rebuilds all prompts and outcomes.
The model weights, local serving software and sampling nondeterminism remain
external dependencies; the cached model revision should be recorded with results.

## Run from the repository root

```sh
.venv/bin/python -m unittest discover -s selves/public_goods -p 'test_*.py'
.venv/bin/python -m selves.public_goods.run --out selves/public_goods/results/inkling-smoke-4096 --seeds 0 --rounds 5 --max-tokens 4096
# Expanded pilot, only after reviewing the short run:
.venv/bin/python -m selves.public_goods.run --out selves/public_goods/results/inkling-expanded --max-tokens 4096
```

Rerunning resumes from recorded calls, including a partially completed round.
Changed code/configuration requires a new output directory. A directory lock
prevents two writers. Partial/corrupt journal lines fail explicitly. `--max-calls`
limits new model calls per episode for an interrupted-run check. Rules and prompts
must stay fixed once data collection begins.

Completed pilot findings and validation: [results/README.md](results/README.md).
