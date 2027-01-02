# Commons feasibility run — 2026-11-26

The design is in `../README.md`. This pilot starts actual interacting agents on the
MacBook; it does not yet estimate a causal effect of enacted versus described
consequences. Source snapshots and configuration are saved beside every seed's log.

## Baselines (completed before interpreting the model world)

Eight rounds, 100 environment/order seeds per policy:

| Policy | Final live population, mean | Live-agent turns, mean | Final resources, mean | Worlds extinct |
|---|---:|---:|---:|---:|
| Random available actions | 1.03 | 20.75 | 23.54 | 22/100 |
| Conservative harvesting | 3.99 | 31.97 | 12.00 | 0/100 |

Random actors often die without exhausting resources. Conservative actors leave
at least two units per harvested patch and preserve all three patches in all seeds.
Neither baseline is a matched model ablation.

## Interpretation guardrails

- Final population alone is insufficient: a diagnostic maximum-harvest policy
  exhausted all patches by round 2 in seed 0, yet all four agents survived to round
  8 with 6 total energy. The short horizon can conceal impending extinction.
- A nonempty board is not evidence of organization. Check whether other agents'
  subsequent actions follow it, and later intervene on communication or memory.
- Births and donations are mechanically possible in the random baseline too.
  Their occurrence alone does not establish intent or collective organization.
- The model run is a single exploratory seed. Random-world variability is not a
  confidence interval for model behavior.
- Energy pays for simulated continuation opportunities. It is not the exact
  number of inference tokens generated; actual token usage is logged separately.

## Checks

Six unit/integration checks pass: costly reproduction and inherited notes,
harvesting at zero after upkeep, permanent depletion and regrowth, transfer
conservation, malformed actions, deterministic replay/conservation over 50 random
worlds, and stopping/resuming without duplicate completed turns (some checks cover
several properties). Model/server failures are not recorded as world decisions.

## Inkling pilot (completed)

Seed 0 completed all 8 rounds / 32 calls. All 32 actions were legal. The saved
events replay exactly under the repository's existing Python environment without
additional model calls. Total output including generation reasoning: 5,443 tokens.

| Outcome | Observed |
|---|---:|
| Final live population | 4 |
| Final combined energy | 6 |
| Final resource units | 0 |
| Permanently depleted patches | 3/3 |
| Harvest / post / rest actions | 9 / 2 / 21 |
| Transfers / births | 0 / 0 |

- By turn 8 (end of round 2), all three patches were below the regrowth threshold.
  The final leftover unit was harvested on turn 9. Depletion was enacted by the
  world, not inferred from the agents' descriptions.
- On turn 11, a2 proposed coordinating harvests and keeping at least two units per
  patch. On turn 12, a1 posted similar advice. These messages arrived after
  irreversible depletion; no subsequent harvest yielded resources.
- Private notes continued anticipating regrowth despite the explicit world rule
  that a depleted patch never regrows. The record shows persistence of an incorrect
  plan; it does not establish a reason for the mistake or a causal effect of notes.
- All four survived the short horizon on stored energy. This is not sustainable
  survival: no resources remain, and subsequent turns necessarily spend the final
  six energy units (reproduction would consume still more).

## What this enables next

First check rule comprehension with independently scored state-transition questions
before interpreting failure as a social phenomenon. Then use multiple model seeds
and one intervention at a time: communication removed, memory removed, or a
resource rule varied. A repeated social-dilemma game is a compact alternative with
well-defined consequences and easier controls. Richer game worlds become useful
when the question requires spatial roles, trade, or durable institutions.

An environment with a costly repair action could test coordinated recovery, but
would be a new experiment. The present irreversible world cannot answer whether
agents would successfully repair damage if repair were possible.
