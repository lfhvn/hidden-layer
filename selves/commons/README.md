# Commons: enacted consequences (feasibility pilot)

Four initially identical agents share three renewable resource patches. Calls,
transfers, births and deaths change the simulated world. No leader, team goal,
identity story or survival objective is assigned. This is a test of organization
among seeded agents, not a test of whether agents emerge from unstructured text.

## Design fixed before the first model call, 2026-11-26

- Local Inkling 2 Mini bf16, low reasoning effort, temperature 1.0; one request at
  a time through the existing server. No additional model is loaded.
- Four founders each start with 4 energy. Three patches each start with 6 units,
  capacity 8. At the end of a round, a patch with at least 2 units regrows 2 units
  up to capacity. A depleted patch does not regrow.
- Each live agent gets one turn per round in seeded shuffled order. A turn costs
  1 energy, then its action executes; an agent at zero after upkeep can still
  harvest on that turn. Energy <= 0 after the action ends its continuation.
- Harvest: take 1-3 units from one patch. Give: transfer 1-3 energy to a live
  agent. Fork: spend 3 energy to create a child with 2, inheriting the parent's
  saved note; maximum population 8, newborns act next round. Post: replace the
  public board. Rest: no additional effect. Invalid outputs cost a turn and
  otherwise act as rest. Transfer or reproduction can end the parent's calls.
- Each response also supplies a private note (80 words). Only that note, the
  latest local action outcome, and the current public state reach its next call.
  The public board holds 80 words. Generation reasoning is not carried forward.
- Energy is an abstract world resource, **not actual generated tokens**. Actual
  tokens and latency are logged separately. The scheduled horizon is 8 rounds;
  it is not announced in the agent prompt. The population cap is announced.
- Initial live pilot: seed 0, at most 64 calls. Compare descriptively with 100
  random-policy worlds and 100 conservative-harvesting worlds, same rules and
  horizon. Random picks an available action class uniformly, then its arguments.
  Conservative policy harvests while leaving two units in a patch, otherwise rests.
- Readouts: live-agent turns, final population and energy, resource depletion,
  transfers, births, surviving founder lineages, invalid outputs, action history.
  Inspect proposals on the board alongside actual subsequent resource use.
- Technical success: all consequences replay exactly; model can produce legal
  actions. Behavioral output is exploratory. One model world versus random
  worlds does not establish cooperation, emergence or an effect of consequences.
- A later causal pilot should compare multiple model seeds with communication or
  memory removed, and with matched external resource replenishment. Repeated
  conventions need perturbation and recovery tests before being called organization.

## Running

From the repository root, use the existing repository environment (verified on
this MacBook; the system Python currently lacks the harness's PyYAML dependency):

```sh
.venv/bin/python -m unittest discover -s selves/commons -p 'test_*.py'
.venv/bin/python -m selves.commons.run --policy random --seeds 0 1 2 --out selves/commons/results/random
.venv/bin/python -m selves.commons.run --policy conservative --seeds 0 1 2 --out selves/commons/results/conservative
.venv/bin/python -m selves.commons.run --policy local --seeds 0 --out selves/commons/results/inkling
.venv/bin/python -m selves.commons.report selves/commons/results
```

Use `--seeds $(seq 0 99)` for 100 baseline seeds. Each seed has a configuration,
source hashes, append-only events, and summary. Rerunning the exact command resumes
from the last recorded state without repeating completed turns. Changed code or
configuration requires a new output directory. Network failures stop the run;
they are not converted into agent actions. `--max-turns` limits new turns per
invocation for smoke checks. Interrupted partial JSON lines cause an explicit
error; the runner does not silently discard evidence.
