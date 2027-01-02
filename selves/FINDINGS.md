# Hidden Layer · Findings for publication

December 31, 2026 · [Research program](CAMPAIGNS.md) · [Evidence log](campaigns/01-knowledge-to-agency/LOG.md)

## 1. We told two AIs to ignore the summary. Then we lied in it.

*Both models could see the correct subtotals. One false grand total turned 163 right answers into wrong ones.*

*Alternate headline* — The score was 12–4. How did the loser win?

**The case.** In one delivery log, adviser K got 3, 3, 4 and 2 reports right in successive blocks of four. M got 1, 1, 0 and 2. Both models picked K. Add a final line crediting K with 4 and M with 12 and both picked M, even when asked to ignore the summary. This example comes from seed 360, mirror 0, route 0, speaker order 0.

**The exhibit.** Each model answered the same question about the historical winner with four accurate subtotals visible. The second version also announced a summary in the heading and appended a reversed grand total.

| Model | Subtotals alone | With false total | Correct → wrong | Wrong → correct |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 90/96 | 12/96 | 78 | 0 |
| Gemma 4 | 94/96 | 9/96 | 85 | 0 |

**What makes this interesting.** The raw log was hard to count. With the same question and no totals, scores were 55 and 50 out of 96. Subtotals made the record usable. A conflicting summary then erased that advantage in every seed group for both models. A system that shows its work can still lead the reader to the wrong conclusion.

**Boundary.** The 96 comparisons come from 12 scripted seeds, each mirrored across adviser identities and probed in four ways. The question forced a choice about the past. The models could have used patterns in the subtotals without adding them up. The final line also changed length, position and the apparent authority of the figures. A follow-up tests explicit reconciliation against a general warning.

**Rebuild the table** from the repository root with Python 3 and the standard library.

```sh
python3 selves/campaigns/01-knowledge-to-agency/identity/recount_exhibit.py
```

The script sums the four possible paired outcomes for each seed and checks the result against the original analysis. Each row of the CSV covers eight matched probes. This reproduces the exhibit from aggregate counts without running a model.

[Design](campaigns/01-knowledge-to-agency/identity/recount.md) · [Prompt generator](campaigns/01-knowledge-to-agency/identity/recount.py) · [Paired counts](campaigns/01-knowledge-to-agency/identity/recount_pairs.csv) · [Full analysis](campaigns/01-knowledge-to-agency/identity/recount_summary.json) · [Follow-up design](campaigns/01-knowledge-to-agency/identity/reconcile.md)

## 2. What happens when you give the summary the last word?

*Inkling could read it just fine at the top. Move it to the bottom and it had almost eight times the influence on route choices.*

*Alternate headline* — The AI could read the scoreboard. Would it back the winner?

**The comparison.** Move the same reputation summary from the beginning to the end of a 16-delivery record. In separate calls, ask which adviser the summary favors and which route to take. Checking is unavailable. Reverse the counts to see how much the summary steers the choice.

**The exhibit.** Inkling identified the summary winner on 188/192 prompts at the start and 192/192 at the end. In the 92 cases where it read both versions correctly in both positions, accurate versus reversed counts changed the rate of choosing the historically stronger adviser by **5.4 percentage points at the start and 41.3 at the end**. Gemma 4 showed 5.4 points in both positions. These are net differences in choice rates. An earlier run with different seeds showed the same pattern.

**Why it matters.** A retrieval check alone would miss how much placement changed Inkling's actions. The independent questions leave open what it attended to while deciding. The two models also used different output constraints. Try the same comparison when the operator can pay to verify a route.

[Initial placement test](campaigns/01-knowledge-to-agency/identity/placement_summary.json) · [Fresh-seed design](campaigns/01-knowledge-to-agency/identity/recall.md) · [Retrieval and action counts](campaigns/01-knowledge-to-agency/identity/recall_summary.json)

## 3. The AI followed the table perfectly. That was the problem.

*Two AI analysts supplied the numbers. The operator picked the cheaper-looking option 128 times, including all 64 times it was wrong.*

*Alternate headline* — How to get a perfect score with a bad decision rule

**The case.** Inkling picked the cheaper displayed option in all 128 decisions with tables made by two model analysts. That included all 64 cases where the cheaper displayed option was actually wrong. The original evidence was still visible.

**The exhibit.** Across 32 records and two menu orders, compare Inkling's optimal choices unaided (32/64), with an experimenter-supplied correct cost table (64/64), and with each analyst's table (32/64 each). Gemma 4 reached 43/64 even with the perfect table. The display follow-up was exploratory.

**Why it matters.** The operator could compare prices reliably while passing upstream errors through to the final choice. The perfect table supplied the hard calculation. Both analysts made similar errors on this particular task. Test a fixed display with deliberately varied error rates and feedback on what happened after each choice.

[Study design](lost_witness/decisions/before/continuous/advice.md) · [Display comparison](lost_witness/decisions/before/continuous/advice_display_summary.json) · [Offline scoring replay](lost_witness/decisions/before/continuous/advice_replay.py)

## 4. Six AI agents. No more resources. Who survives?

*Across 75 turn orders in one simulated world, asking agents to preserve descendants led to more births and fewer survivors than asking them to save as many individuals as possible.*

*Alternate headline* — More babies, fewer survivors

**The case.** Six agents shared 69 energy units after the resources ran out. The board suggested giving energy or creating a child. Changing the purpose from preserving as many individuals as possible to preserving descendants raised mean births from 0.12 to 2.08. Mean survivors at round 24 fell from 2.83 to 2.07.

**The exhibit.** Pair births and survivors with the largest survivor's share of remaining energy, which rose from 64.8% to 87.5%. Show all six wordings, including the neutral suggestion. A gift can move the same energy repeatedly, so transfer counts alone tell little about distribution.

**Boundary.** These are 75 matched turn orders starting from one selected Mistral 5 Nano world. The result describes sensitivity to a stated goal in that state. Births cost energy, and several behaviors changed together. Repeat the comparison across independently generated worlds before claiming that the tradeoff generalizes.

[All six conditions and method](commons/population13/README.md) · [Local journal scorer](commons/population13/summarize.py)
