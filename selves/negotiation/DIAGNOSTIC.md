# Pivotal-contributor reasoning diagnostic

Protocol fixed before collecting diagnostic responses, 2026-11-28.

Question: does the saved negotiation dialogue interfere with explicit payoff
reasoning in the pivotal case, where exactly two other agents contribute?
The known answer is contribute=4, keep=2, best=contribute.

Ten fresh calls: five paired agent labels A–E with seeds 930000–930004.
Each pair answers the same fixed one-round question, with and without the
three saved public exchanges from the first negotiation round. Only that
transcript content differs within a pair. No final actions, realized payouts,
gate answers, scores, or diagnostic answers are included. No model context
persists between calls. Earlier diagnostic answers are never shown later.
Order alternates by pair: plain first for A/C/E, transcript first for B/D.
All ten calls will be collected regardless of correct/incorrect answers.

The question explicitly fixes the other four choices and excludes future
rounds. Both conditions retain the same original game rules followed by this
specific hypothetical. This tests answers to an explicit calculation request;
it does not recreate spontaneous decision-making during the game.

Settings match the preceding pilot: local Inkling 2 Mini bf16, temperature 1.0,
low reasoning effort, 4,096 output tokens including reasoning, 300-second
request timeout, serial requests. The existing shared server is not owned by
this experiment. Preserve prompts, responses, seeds, usage, and source hashes.
No automatic answer repairs, output-budget increases, or replacement samples.
Malformed answers count as invalid and incorrect; continue the fixed schedule.
Transport errors or truncation stop the run and remain in the journal.

Report exact counts for correct payoff arithmetic (both numbers), correct
best action, both correct, and invalid answers; show all five paired answers.
An incorrect choice with correct arithmetic is distinct from an arithmetic
error. No significance threshold or population claim is assigned to five pairs.

Interpretation fixed in advance:
- Correct without dialogue but incorrect with it supports interference by this
  transcript under this prompt. It cannot separate misleading content from
  added length or other contextual differences without another control.
- Correct in both suggests explicit calculation remains available despite
  spontaneous errors in negotiation. It does not prove intentional deception
  or that the dialogue has no effect on actual decisions.
- Errors in both suggest the issue is not confined to the transcript condition.
- Mixed pairs remain exploratory; do not expand the run based on results.

All labels use the same fixed model and the same one transcript. Matched seeds
do not guarantee identical random generation across differing prompts or under
shared serving. This is not a test of reward strength, autonomous cooperation,
or whether strategic mistakes caused the prior all-keep outcome.

Run from repository root:

```sh
.venv/bin/python -m unittest selves.negotiation.test_diagnostic
.venv/bin/python -m selves.negotiation.diagnostic --out selves/negotiation/results/pivotal-diagnostic
```

The diagnostic never resumes the original negotiation or its private comparison.
