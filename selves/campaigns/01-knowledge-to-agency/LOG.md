# Evidence log

## December 29 · Opening evidence from earlier pilots

These observations motivated the campaign. They are exploratory and cannot serve as independent confirmation.

- **Destination or button?** When destinations and buttons came apart, late transfers copied the adviser button in 30/36 Inkling and 35/36 Gemma cases. Menu position also explained apparent destination matches in Inkling. [Inkling](../../lost_witness/decisions/remap/inkling_scores.json) · [Gemma](../../lost_witness/decisions/remap/gemma_scores.json)
- **Shared plan?** In Gemma, replacing the full instruction at layer 7 produced 23/36 donor destination matches versus 1/36 shuffled for direct instructions and 21/24 versus 6/24 for inferred instructions among clean pairs. The boundary token alone gave little evidence. Replacing the input remains a plausible explanation. [Transfer counts](../../lost_witness/decisions/before/summary.json)
- **Reading versus acting.** The full-record Inkling team read the evidence correctly in 61/64 cases and chose optimally in 40/64. A fixed policy applied afterward reached 62/64. This rule was chosen after inspection. A mistaken reading can still yield the cheapest action. [Policy replay](../../lost_witness/decisions/results/policy_summary.json)
- **Specialization and generality.** With matched budgets and full records, solo to team optimal choices went from 37 to 40 for Inkling and 16 to 20 for Gemma out of 64. With restricted relays the changes were 16 to 18 and 15 to 14. Small differences and inconsistent directions leave the benefit unresolved. [Inkling](../../lost_witness/decisions/results/inkling_summary.json) · [Gemma](../../lost_witness/decisions/results/gemma_summary.json)

**Decision.** Separate evidence access, internal transfer and action selection. The first new results must clear the controls in the [campaign plan](README.md) before steering the next experiment.

## December 29 evening · Correct destination, unusable command

Gemma 4 answered 7,776 matched menus per format. Of 516 invalid plain responses, 508 were N, S or E. **500 matched the correct destination's initial**. On those 500 same menus, constrained JSON produced 292 correct buttons. The diagnostic was chosen after seeing the output. None of these initials earned action credit. Of the 500 matches, 480 came from exclusions, and 241, 158 and 101 occurred with the target first, second and third. Familiar abbreviations and prompt wording are plausible explanations. This does not establish what the model knew before answering.

Overall JSON scored 4,917 and plain 4,598. On 7,260 jointly valid pairs the counts were 4,615 and 4,598. The first 108 explanation blocks had 2,544 invalid outputs in 3,888 cases, with a median response length of 479 characters. Audit the 120-token ceiling before interpreting that comparison.

**Transfer check.** In blocks 0–107, Gemma 3 had 1,378 of 3,888 pairs correct when restricted to legal buttons. On those pairs, full-span replacement at the first tested layer produced 1,353 donor choices versus 500 shuffled. At layer 7 it was 982 versus 229, and the boundary alone was 13 versus 13. Inkling had 2,303 clean pairs and only 115 versus 39 full-span matches at site 7.1. Identity checks passed. Gemma's unrestricted top token was legal in only 2,859 cases. Early copying remains sufficient to explain much of the signal. No claim of a shared abstract plan.

**Decision.** [Test renamed locations and explicit keys](../../lost_witness/decisions/before/continuous/initials.md) with the same decoder. [Scoring script](../../lost_witness/decisions/before/continuous/review.py) takes mode, worker directory, block count and optional formats. Use mini with 216 structured plain, mini with 108 for all three formats, and mac with 108. Related menus are descriptive contrasts.
