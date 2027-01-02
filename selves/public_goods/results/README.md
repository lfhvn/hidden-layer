# Five-agent public goods: first completed pair

Completed on 2026-11-26, local Inkling 2 Mini. **Neither condition produced a
successful project.** This is one five-round episode per condition, not evidence
that communication generally fails or that agents cannot self-organize.

| Measure | Private planning | Communication |
|---|---:|---:|
| Successful projects | 0/5 | 0/5 |
| Contributions across 25 individual decisions | 1 | 1 |
| Contributing agent and round | E, round 1 | B, round 4 |
| Total group earnings | 48 | 48 |
| Game calls | 50 | 50 |
| Output tokens, including reasoning | 23,926 | 56,371 |
| Input tokens | 36,329 | 72,445 |
| Summed model-call time | 652.3 seconds | 1,518.5 seconds |

Always keeping would give the group 50 credits over five rounds. A scripted
rotation of exactly three contributors would give 120, with 24 per agent. These
are reference policies under the same payoff rules, not additional model runs.

## What the trace shows

- Private planning had one unsuccessful contribution, then four all-keep rounds.
- Communication produced requests for named peers to contribute while the speaker
  kept its own credits. It did not produce a three-agent contributing coalition.
- In communication round 4, B's message said it would keep, but its action was
  contribute. Statements of intent therefore cannot substitute for actions.
- Some notes incorrectly claimed keeping dominates contributing. If exactly two
  others contribute, contributing earns 4 and keeping earns 2: a direct
  counterexample. However, keeping is rational when too few others are expected
  to contribute, and the all-keep profile is itself a pure Nash equilibrium.
- The model passed the four-case arithmetic check in all five seeded gate calls.
  Passing that check did not ensure correct counterfactual strategic reasoning.
- Agents sometimes requested another reply despite the explicit one-exchange
  communication rule. This is not a test of unrestricted negotiation.

The primary measured difference in this pair is zero. Do not treat the ten rounds
as independent replications or use them to infer an effect of communication.
Condition order was private first, labels were fixed, the horizon was short and
announced, and all agents used the same model. Communication also increased input
length and actual reasoning/output consumption despite matched call counts and
maximum output budgets. There was no training or weight update.

## Attempts and provenance

1. `inkling-pilot/comprehension`: five correct preflight checks; no gameplay.
2. `inkling-smoke`: five correct checks, then the fourth private note exhausted
   2,048 output tokens without final text. No round completed. The failed call and
   failure summary are preserved; the communication episode was not attempted.
3. `inkling-smoke-4096`: a documented fresh attempt with a 4,096-token allowance in
   both conditions. Five correct checks followed by all 100 game calls, with no
   malformed or truncated outputs. All ten rounds completed.

The completed pair took 36.2 minutes of game-call time, excluding comprehension
checks, the failed attempt and orchestration overhead. This is substantially
slower than a quick interactive simulation. The larger 20-round/two-pair design
has not been run or scheduled.

Canonical outcomes: `inkling-smoke-4096/comparison.json`. For each condition,
`seed-0/<condition>/events.jsonl` contains prompts and final outputs;
`rounds.json` contains notes, simultaneous choices and payoffs; `summary.json`
contains episode metrics. Configurations include source hashes and source
snapshots. `environment.json` records cached weights revision and serving
versions. `verification.json` records metrics computed from the raw call logs.
The experiment tracker's initial zero latency placeholder was corrected from
those logs; that correction is explicitly recorded in its summary. Raw events
were not changed. The runner still writes that placeholder in tracking records;
use event latencies for subsequent cost reporting until that reporting issue is
fixed in a new source version.

## Verification and next decision

Both completed episodes were replayed with a model callback that raises if called:
zero extra inference calls and exact outcomes. All six public-goods tests and all
six existing Commons tests pass. Python compilation and whitespace checks pass.
The repository-wide pytest command could not start because pytest is not installed
in the repository environment; no claim of a full repository test pass is made.

Before a larger social experiment, the next proposed calibration is to check
pivotal versus nonpivotal choices while holding other agents' actions fixed, and
establish a practical inference budget. Then decide whether the research question
calls for one message exchange or multiple negotiation turns. Neither follow-up
has been implemented or run.
