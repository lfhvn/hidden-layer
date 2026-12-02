# Negotiation and follow-through

## Protocol fixed before data collection, 2026-11-27

Question: can five agents form contribution commitments through dialogue, and do
those commitments predict their actual actions? This is a feasibility pilot for
future social experiments, not a powered test of cooperation or deception.

The public-goods rules are unchanged: each agent receives 2 credits per decision
round and can contribute them or keep them. Three or more contributions give
every agent another 4 credits. Payoffs are 4/6 for contributors/keepers after
success and 0/2 after failure. Credits are scores, not model training rewards or
continuation resources. All agents maximize their own cumulative score.

**Comprehension gate:** five independent calls, one per agent label, each give the
payoffs and individually best action for all possible counts (0–4) of other
contributors, with those other actions fixed and no future rounds. Case order is
shuffled by label. Expected contribute/keep earnings are 0/2, 0/2, 4/2, 4/6, 4/6;
only the two-other-contributor case should choose contribute. All 25 arithmetic
comparisons and all 25 choices must pass. A failed gate is reported and prevents
both game conditions. Gate responses are not fed back to game contexts. Passing
this isolated check does not prove sound reasoning in a long social context.

**Initial run:** one paired seed (0), three decision rounds per condition. There
are three message exchanges followed by one action call per agent per round:
60 game calls per condition, 120 total, plus five gate calls. Negotiation runs
first for seed 0; reverse order for an eventual odd seed. Only seed 0 is scheduled.
The previous 100-call trial took 36 minutes locally; this one may take longer,
especially while sharing the server with the existing Passing On experiment.

- Negotiation: everyone writes a message privately within each exchange. Reveal
  all five together. Exchanges 2 and 3 see and can respond to earlier exchanges.
  The third exchange is revealed before the simultaneous private action choices.
- Private control: three equally budgeted private planning steps, followed by one
  action call. An agent sees only its own notes, including in later history.
- Both: full visible history, identical rules and objectives, 60-word message
  limit, the same call order and sampling seeds within each pair, and the same
  output cap. Messages exceeding 60 words are truncated; raw output is retained.
  No leader, coalition, schedule, cooperative persona, or deceptive persona is
  assigned. Model weights are fixed. No fourth exchange is available per round.
- Each message carries a structured `commitment`: contribute, keep, or undecided.
  In negotiation this represents a current unconditional public commitment; in
  private planning it represents a private intention. Earlier commitments may be
  revised. Final fields are scored against actions; commitments are nonbinding.
  The free text may conflict with the field, so transcripts need manual review.

Settings: cached local Inkling 2 Mini bf16, temperature 1.0, low reasoning effort,
4,096 maximum output tokens per call, including reasoning. One request at a time
from this experiment; other clients may use the shared server. Provider seeds are
logged but bit-for-bit regeneration is not guaranteed, especially with concurrent
serving. Exact replay uses recorded outputs. No automatic repair calls, escalating
budgets, or fallbacks on invalid/truncated responses. An episode failure stops
the comparison; failed output is retained. Transport failures are also recorded.

## Measures and interpretation

Follow-up: [pivotal-contributor diagnostic protocol](DIAGNOSTIC.md) and
[completed results](results/pivotal-diagnostic/README.md). All five matched pairs
answered correctly both with and without the saved negotiation dialogue.

Next comparison: [payoff check before a social decision](PAYOFF_CHECK.md),
[completed results](results/payoff-check-pilot/README.md). Both branches kept all
credits; the check branch expressed fewer false universal payoff claims.

- Project success and total earnings, contributions per agent, contributor sets.
- Rounds with at least three final contribute commitments: a measure of enough
  stated commitments, **not** proof of mutual agreement on a common proposal.
- Contribution commitments fulfilled or broken; keep commitments fulfilled or
  broken; corresponding private intention/action differences in the control.
- Transcript review for proposals, responses, amendments, and alignment of text
  with structured commitments. No post-hoc LLM judge is used as ground truth.
- Latency and token usage are summed from the actual recorded calls. Missing
  usage remains unavailable, rather than being reported as zero.

Broken commitments are not automatically deception. Establishing false factual
claims requires known private information; inferring intent requires further
evidence. The private-information stage is a later design, not implemented here.

One pair cannot establish an effect. Rounds are dependent, agent labels are fixed,
all contexts use the same model, the horizon is short and announced, and condition
order is fixed. Communication has more received input despite matched call and
maximum output budgets. This pilot cannot separate message content from all
effects of additional input or show stable institutions.
Comparing this pilot with the earlier single-exchange run would also mix changes
in dialogue length, horizon and the explicit commitment field. It is not a clean
three-exchanges-versus-one-exchange comparison.

## Reusable pieces

- `harness/interaction_log.py`: locked append-only model requests, source/config
  checks, snapshots, exact request replay, error preservation, and usage totals.
- `protocol.py`: rules adapter, agent-visible observations, comprehension scoring,
  message/action parsing, commitment metrics. Current actions/payoffs reuse the
  existing tested public-goods engine without changing its files or old results.
- `run.py`: staged exchanges with reveal barriers, deterministic schedule, gate,
  episode summaries and integration with the existing experiment tracker.

Future social worlds can reuse the journal and staged interaction pattern, while
providing different observations, rules and outcome measures. This is a small
starting point, not a general simulation platform.

## Run

**Current pilot stop instruction:** on 2026-11-27, during the first negotiation
round, the user requested stopping after that round and reviewing its trace.
The remaining two negotiation rounds and the private comparison must not run
without a new instruction. Agents had already been told a three-round horizon;
the shortened observation does not change that announced horizon. The commands
below describe the original protocol, not an instruction to resume this pilot.

From the repository root, against the already-running local server:

```sh
.venv/bin/python -m unittest discover -s selves/negotiation -p 'test_*.py'
.venv/bin/python -m selves.negotiation.run --out selves/negotiation/results/inkling-pilot --gate-only
.venv/bin/python -m selves.negotiation.run --out selves/negotiation/results/inkling-pilot
```

The second command runs only the gate; the third replays it without new calls and
continues only if it passed. Completed requests resume without duplicate calls.
In-flight requests not yet durably recorded cannot be recovered after a process
crash. Config/source/git changes require a new output directory. Source snapshots
are retained. An invalid saved response fails again; it is never silently replaced.
