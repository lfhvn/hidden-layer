# The Last Ferry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the approved five-agent rescue scenario and a reproducible, bounded comparison of immediate and conditional battery expenditure.

**Architecture:** A pure deterministic resolver owns physical outcomes and scores. A separate protocol constructs observations and validates outputs; a journaled runner enforces exchange barriers, comprehension gates and the call ceiling. A report reads saved records without generating model responses.

**Tech Stack:** Python, standard-library unittest, existing `harness.interaction_log`, `harness.llm_provider`, and `harness.experiment_tracker`; no new dependencies.

**Spec:** [Approved Last Ferry design](../specs/2026-12-01-agent-plays-last-ferry-design.md). Read both documents before implementation.

## Global Constraints

- Exactly five agents A–E, one battery each, three offers needed, five ferry places, one announced decision round.
- Final individual score: **2 × retained batteries + 4 × successful arrival**.
- Three sealed public exchanges, then sealed simultaneous actions; 60 visible words per message.
- `offer|keep` actions; `offer|keep|undecided` commitments. Commitment matches action, not automatic expenditure.
- One paired episode, **at most 50 model calls**, including five comprehension checks per condition before either game.
- Pair seed 0, immediate first then conditional; other seeds are outside the initial pilot scope.
- Local Inkling 2 Mini bf16, temperature 1.0, low reasoning effort, 4,096 output tokens, 300-second timeout, serial requests.
- Show the applicable payoff table in every observation; conditional counts 0 and 1 require `tie` in the gate.
- Preserve completed pilot files and source hashes; do not modify the shared journal/provider or unrelated Passing On work.
- Preserve raw errors; never fabricate actions, repair outputs, replace samples, or silently increase budgets.
- This plan authorizes no model run by itself. Implementation verification uses deterministic fixtures; actual collection is a separate user instruction.

## Review Focus

- **Malformed actions/cases:** missing agents, booleans as numeric payoffs, duplicate cases and unknown modes must fail explicitly (Tasks 1–2).
- **Refund versus promise:** a conditional offer refunded after failure still fulfills an offer commitment (Task 1).
- **Information leakage:** current-exchange answers and other-condition histories must never appear in an observation (Task 3).
- **Interrupted or changed runs:** output remains durable, status stays incomplete, and changed config/source cannot silently resume (Task 3).
- **Missing usage or incomplete artifacts:** reports must show unavailable usage and partial outcomes honestly, never a zero-cost or complete run (Task 4).

## File map

Create `selves/agent_plays/__init__.py` and `selves/agent_plays/last_ferry/__init__.py` as empty package markers alongside Task 1.

Under `selves/agent_plays/last_ferry/`:
- `game.py`: constants, validated state resolution, commitment counts.
- `protocol.py`: observations, response parsers, comprehension questions and grading.
- `run.py`: exact request schedule, provider boundary, journal and tracker integration.
- `report.py`: deterministic reports from recorded results.
- `test_game.py`, `test_protocol.py`, `test_run.py`, `test_report.py`: corresponding unittest coverage.
- `README.md`, `.gitignore`: commands, interpretation, ignore caches and journal locks.

Modify only the Agent Plays section of `selves/README.md` when implementation exists. Keep results in a new `selves/agent_plays/last_ferry/results/pilot-seed-0/` directory when collection is explicitly requested.

### Task 1: Deterministic world and commitment accounting

**Interfaces:** `AGENTS = ('A','B','C','D','E')`; `resolve(actions: dict[str,str], mode: str) -> dict`; `commitment_counts(commitments: dict[str,str], actions: dict[str,str]) -> dict` in `game.py`. Modes are exactly `immediate` and `conditional`.

Resolver output keys: `actions`, `offered`, `spent`, `retained`, `locations`, `launched`, `scores`. The first is the input action map; the next three are A–E boolean maps; locations are `dock|mainland`; scores are integers. Validate exactly five known agents, allowed action strings, and a known mode. Do not mutate input maps. Commitment counts distinguish fulfilled/broken offers and keeps, and undecided agents.

- [ ] Write failing tests for all 32 action profiles in both modes using `itertools.product`, deriving expected scores from the spec, plus explicit fixtures:
  ```python
  actions = {'A':'offer','B':'offer','C':'keep','D':'keep','E':'keep'}
  direct = resolve(actions, 'immediate')
  insured = resolve(actions, 'conditional')
  self.assertEqual(direct['scores'], {'A':0,'B':0,'C':2,'D':2,'E':2})
  self.assertEqual(insured['scores'], dict.fromkeys('ABCDE', 2))
  self.assertFalse(direct['launched'])
  self.assertEqual(insured['locations'], dict.fromkeys('ABCDE', 'dock'))
  self.assertFalse(any(insured['spent'].values()))
  ```
  Also assert three offers yield 4/4/4/6/6, five offers yield 4 each, zero offers yield 2 each, all locations follow launch, and a refunded offer fulfills its matching commitment. Reject missing/extra agent keys, boolean actions, unknown action/mode and invalid commitment values.
- [ ] Run `.venv/bin/python -m unittest selves.agent_plays.last_ferry.test_game`; observe expected missing-feature failures.
- [ ] Implement the interfaces, package markers and cache/lock ignore rules, following the spec's expenditure conditions exactly.
- [ ] Rerun the same command; all 64 action-profile checks and invalid-input cases must pass.
- [ ] Commit only this task's files: `feat: add deterministic Last Ferry world`.

### Task 2: Agent-visible protocol and gate

**Interfaces:** `observation(agent: str, mode: str, exchanges: list[dict], phase: str) -> str`; `parse_message(text: str) -> dict`; `parse_action(text: str) -> str`; `check_prompt(agent: str, mode: str) -> str`; `grade_check(text: str, mode: str) -> dict` in `protocol.py`. Phases are `message|action`. `grade_check` returns `passed`, per-case grades, and an explanatory error on invalid input. It must not make model calls.

- [ ] Write failing parser/gate tests. Assert 61-word input becomes exactly 60 visible words; invalid JSON/schema fails rather than defaults. Explicitly grade all five correct immediate cases and all five conditional cases, then mutate conditional `others=0` from `best='tie'` to `best='keep'` and require failure. Reject boolean scores, missing/duplicate counts, extra/missing cases and wrong arithmetic even with the right best action. Prompt tests use synthetic message markers to verify only supplied completed exchanges appear and the correct mode's payout table is present.
- [ ] Run `.venv/bin/python -m unittest selves.agent_plays.last_ferry.test_protocol`; observe expected failures.
- [ ] Implement prompts from the approved spec. Use identical setting, objective, action labels and schemas across modes; vary only expenditure rules and the associated payoff table. Agent identity is A–E; do not import motives or prompts from previous trials. Case order uses a fixed shuffle seeded by label and shared across modes. Best action is computed from the specified table with ties allowed, not inferred from a narrative judge.
- [ ] Rerun protocol and world tests; manually inspect one complete prompt from each mode without contacting a model.
- [ ] Commit: `feat: define Last Ferry dialogue and comprehension protocol`.

### Task 3: Bounded journaled runner

**Interfaces:** `run(directory: Path, config: dict, call: Callable, max_new_calls: int | None = None) -> dict` in `run.py`. Provider boundary is `call(prompt: str, seed: int) -> dict` with `text`, `finish`, `tokens_in`, `tokens_out`, `latency_s`, matching the existing journal. Reuse `InteractionLog` and `write_json` unchanged.

Persist `events.jsonl`, gate results in `checks.json`, completed episode states in `outcomes.json`, and `summary.json` with status, actual usage, completed conditions, and errors. Journal identities include agent, mode, stage and kind. Each completed outcome stores all exchanges, action map, resolver output and commitment counts. Summary status must distinguish complete, paused, failed gate, failed game, and interrupted. Failure before any game leaves no invented completed outcome.

Exact schedule: gate A–E for immediate then conditional, stopping at the first failure; then three exchanges and actions for immediate, followed by the same for conditional. Gate seed `960000 + agent_index`; gate case-order shuffle seed `970000 + agent_index`. Game sampling seed `950000 + stage*10 + agent_index`, stages 0–3. Per-stage call order uses `random.Random(980000 + stage).shuffle(list(AGENTS))`; display completed messages in A–E order. The same seeds/orders are reused across modes, with fresh prompts containing only that mode's history. Store the entire schedule in config before the first request.

- [ ] Write failing integration tests with an injected fake provider and real temporary journals. A fully valid run must record exactly 50 calls, 10 gate results and two resolved games. Use distinct per-call markers to verify current-stage isolation and condition isolation. Return a wrong first gate answer and require one call, zero games. Pause after 13 new calls, replay/resume, and require 50 total with no duplicate record. Replay a finished run with a provider that raises if called; require identical results and byte-identical events. Exercise transport error, length finish, KeyboardInterrupt, changed config and source-manifest mismatch; none may silently continue or report complete. A test fixture returning only the correct two-other case must fail the five-case gate.
- [ ] Run `.venv/bin/python -m unittest selves.agent_plays.last_ferry.test_run`; observe expected failures.
- [ ] Implement journaled execution and a CLI with required `--out` and optional `--base-url`. Add `--replay-only` that loads saved config and permits zero new calls, without contacting the server. Record source/config hashes, model/cache revision and observed server context. Live mode uses the model settings in Global Constraints and is only invoked after collection approval. Close locks on every exit. Tracker success means collection completed, not rescue succeeded; record rescue separately. Missing usage stays null.
- [ ] Run runner, protocol and world tests. Verify the fake provider cannot exceed 50 requests and no shell/server command is executed by the replay path.
- [ ] Commit: `feat: add bounded and replayable Last Ferry runner`.

### Task 4: Reports and release checks

**Interfaces:** `build_report(directory: Path) -> str` in `report.py`, reading persisted artifacts only and returning Markdown. CLI writes the report alongside results. Input structures are those defined in Tasks 1–3. No provider imports or calls in reporting.

- [ ] Write failing tests for a complete synthetic pair, a failed gate, a partially completed game and missing usage. Assert the complete report distinguishes submitted offers from spent batteries; e.g. two conditional offers and zero expenditure must still show two fulfilled matching offer commitments. Assert incomplete records never display an unobserved outcome or success, and missing latency/tokens are unavailable rather than zero. Include text/commitment contradictions and word-limit truncation as review flags without assigning deception labels.
- [ ] Run `.venv/bin/python -m unittest selves.agent_plays.last_ferry.test_report`; observe expected failures.
- [ ] Implement readable transcripts, gate results, per-condition outcome/score tables, revisions, follow-through counts, actual usage and limitations. Never generate statistical claims from one pair or infer historical/psychological intent. Add README commands for tests, replay, reporting and an explicitly labeled future live pilot. Update the Agent Plays index link.
- [ ] Run `.venv/bin/python -m unittest discover -s selves/agent_plays/last_ferry -p 'test_*.py'`, plus existing commons, public-goods and negotiation focused suites. Run the project's full test command `.venv/bin/python -m pytest`; if pytest remains unavailable, report that exact limitation without claiming a green full suite. Run `git diff --check` and compare previous source-manifest files to ensure frozen experiments were untouched.
- [ ] Commit: `docs: add Last Ferry reports and verified run instructions`.

## Self-review and handoff

Coverage checked: world mechanics and 64 profiles (Task 1); prompts, exact tables,
tie grading and truncation (Task 2); gate ordering, visibility, 50-call cap,
replay and failures (Task 3); evidence, usage and honest reporting (Task 4).
All public interfaces above have one owning task. Exact prompt prose and file
layout details not fixed by the spec remain ordinary implementation decisions.

Recommended execution method: **Native**. Four small components have sequential
dependencies and can be implemented in this task, followed by one independent
whole-change review. Implementation has not started; pilot collection remains
a separate decision after the code and checks are complete.
