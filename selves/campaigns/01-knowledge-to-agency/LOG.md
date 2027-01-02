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

## December 30 · A correct initial was specific to the prompt

The [registered test](../../lost_witness/decisions/before/continuous/initials.md) did **not** generalize. The renamed docks yielded zero correct initials in 432 implicit-key trials. Even with compass names, the original concentration in exclusion prompts disappeared. All 18 correct initials now occurred with direct instructions and XYZ keys, 16 for east. The wording and the set of named places changed together from the opening study. This narrows the finding to particular prompts, with no evidence here for a general tendency to emit a destination initial.

Explicit keys eliminated invalid outputs (36/864 down to zero) while correct actions slipped from 617 to 607 out of 864. No generation hit the token ceiling. [Counts by target, position and key set](../../lost_witness/decisions/before/continuous/initials_counts.txt) · [Scorer](../../lost_witness/decisions/before/continuous/score_initials.py)

The original explanation condition produced 4,742 invalid responses out of 7,776. Of 2,972 cases valid in all three formats, explanations yielded 2,910 correct choices. That subset selects for successful completion. The original worker did not save termination reasons, so we cannot separate truncation from other failures. Do not claim a reasoning benefit.

**Decision.** Retire the initials branch. Move to a [prospective policy test](../../lost_witness/decisions/before/continuous/policy_trial.md) that measures the cost of decisions given the very same report.

### Completed transfer controls

All 15,552 case files passed stimulus and identity checks. Among pairs where both original choices were correct under legal-button scoring, Gemma 3 followed the donor on 2,918/2,973 full-span transfers after layer 0 versus 1,102 shuffled. Layer 7 produced 2,198 versus 463. Its last pre-menu token alone yielded 25 versus 23. Inkling's first layer 7 visit gave 228/4,880 versus 73 for the span, and 67 versus 69 for the boundary. Inkling scored higher on the unmodified task (5,866 versus 4,699 correct out of 7,776 each). Ease of transfer therefore does not rank task ability. Inkling's repeated layer visits make a single intervention difficult to compare directly with Gemma.

The unrestricted top token was legal on 5,990 Gemma and 7,527 Inkling trials. Both favored correct answers in the last printed position. Early replacement can supply enough input to recompute the answer. These interventions do not isolate a reusable plan. [Full counts](../../lost_witness/decisions/before/continuous/transfer_counts.txt) show all pairs then both-correct pairs, each ordered as full span, shuffled span, boundary, shuffled boundary and first differing token. Shuffling permutes coordinates of the activation difference.

### A correct report still led to a costly check

The [prospective trial](../../lost_witness/decisions/before/continuous/policy_trial.py) supports the fixed rule on mean excess cost. It saved 1.5 cost units per scenario (0.75 versus 2.25) and selected the optimal action in 320/512 versus 160/512 scenarios. These are replays of 32 reader and 96 unique operator prompts, with prices and menu order crossed. No independent 512-trial inference is warranted.

The reader never said unknown. It was right on all 16 reliable records and wrong on all 16 faulty ones. Supplying the correct state directly reduced model excess cost only to 2.20. Across the 64 unique operator prompts with a known open route, it bought a check 48 times despite free delivery to a guaranteed destination. It picked the correct route only eight times. On 16 matched unknown-state price pairs it switched action three times, optimally each time.

**Important reversal.** With faulty reports the cautious model incurred 0.50 excess cost versus the rule's 1.50. A rule that trusts a mistaken handoff can amplify the mistake. Reading correctness and evidence reliability coincide here, so this trial cannot separate their effects. The result concerns this prompt and model. Next test whether renaming check and explicitly displaying outcome costs changes the preference for verification. [Counts](../../lost_witness/decisions/before/continuous/policy_counts.txt) give scenario count, optimal count and mean excess cost. Correct and incorrect refer to the original reader even in oracle rows.

## December 30 morning · The order of costs changed the action

**Inkling made the optimal choice 12/96 times when the paid check's price appeared first and 62/96 when it appeared second.** In each pair the final menu, known route and cost values were identical. Moving the check entry from first to second corrected 51 choices and spoiled one. This exploratory control isolates order in the cost list while holding the action menu fixed. It does not identify why position mattered.

| Optimal choices of 96, label “check” | No cost list | Check first | Check middle | Check last |
| --- | ---: | ---: | ---: | ---: |
| Inkling | 17 | 12 | 62 | 55 |
| Gemma 3 | 77 | 19 | 29 | 9 |

The original comparison added a cost list with check last. It helped Inkling and hurt Gemma 3 across both place pairs. With the paid option called “pass”, counts without and with that list were 49 and 63 for Inkling, 38 and 48 for Gemma 3. All unrestricted top tokens were legal at the prefilled answer position. These are permutations of related scenarios. Display order was tested after seeing the original contrast. [Study plan](../../lost_witness/decisions/before/continuous/check_cost.md) · [Local counts](../../lost_witness/decisions/before/continuous/check_local_counts.txt) give total, optimal, paid, summed excess cost and legal top tokens. Local strata amber and cedar refer to north/south and east/west respectively.

[Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions](https://arxiv.org/abs/2308.11483) examines rearranging answer choices. The distinction here is that the evidence display can change the action with that answer order held fixed. Treat apparent caution as sensitive to presentation before interpreting it as a stable preference.

**Gemma 4 on the Mini.** All 32 overlapping controls agreed. Adding the cost list with check last raised optimal choices from 12 to 73 of 96 (62 gains and one loss), versus 18 with renaming alone. Paid actions fell from 77 to six, but wrong routes rose from seven to 17. Lower verification frequency alone is a poor success measure. [Mini counts](../../lost_witness/decisions/before/continuous/check_cost_counts.txt) give total, optimal, paid and summed excess cost. Its place names and decoder differ from the local pair.

**Next decision.** Test whether a sender's ordering of equivalent facts changes the receiver's cost in fresh handoffs. Counterbalance both orderings independently. Preserve an explicit price comparison as a control and score losses, including costly misroutes, before drawing conclusions about trust.

## December 30 · Where does the decision change?

[Design](../../lost_witness/decisions/before/continuous/decision_trace.md) · [Ten-row trace](../../lost_witness/decisions/before/continuous/trace_summary.json) · [Four-row repeat](../../lost_witness/decisions/before/continuous/width_summary.json)

We exchanged Inkling's hidden state between two presentations of the same costs. Each prompt kept its own text and menu. At the final prompt token, swapping layer 17's output corrected 0/44 errors on its first visit, 6/44 on its second and 34/44 on its third. The third visit also induced 38/44 errors in reverse. Both directions flipped in 29 pairs. The shuffled change corrected one and induced three. The actual third-visit swap left all 104 choices in stable pairs unchanged. Correct-minus-check margins moved by +1.84 and −1.75 on average. At the final layer all 44 switched both ways, a positive control for copying a prepared answer.

At layer 17's third visit, held-out menu-order probes recovered the reported route on 192/192 prompts, paid price on 185/192 and eventual choice on 176/192. The same route was recoverable on 187/192 at layer zero. The readout may exploit surface features. The reported destination and the cheapest route coincide. Recoverability does not establish that the model evaluated costs correctly. Only the final token was probed, and the recurrent block history remained in place during transfers.

The ten-row baseline differed from the original in 18/96 pairs. We therefore defined gains from each run's unmodified rows separately and repeated the strongest sites at the archived batch width. All ten-row unmodified choices had legal top tokens. The ten-row trace and four-row repeat reuse cases. The repeat checks numerical sensitivity, not generalization.

**Original width.** All 192 unmodified choices and all three legal logits per prompt reproduced exactly. Of the original 51 order-sensitive gains, the third layer-17 visit corrected 40 and induced 45 errors in reverse, with both effects in 35 pairs. The shuffled control scored one and five respectively. One of 88 stable choices changed. The final layer corrected 50 and induced 51. The single opposing pair was retained outside the gain and stable counts. The two widths differed on 18 individual choices.

**Decision.** The late state can change a decision, but it might already contain the selected action. Before attributing the effect to a cost computation, transfer between fresh cases with different route names and different optimal actions. Include unknown reports where verification is cheapest. Check whether recipients use their own best action or copy the donor. Reserve population studies until the behavioral distinction is clear.

## December 30 afternoon · Did the answer move, or did the decision improve?

**The late state mostly transferred the donor's chosen action.** In 54 directions where the clean choices differed, the layer 17 third-visit transplant produced the donor's answer 48 times. Shuffling the difference did so 11 times. The final layer did so 54 times. Mean excess cost in this subset rose from 1.35 to 2.26 at layer 17.

| Recipient before the transfer, donor correct | Result at layer 17 | Shuffled |
| --- | ---: | ---: |
| Wrong, same optimal action | 6/7 repaired | 0/7 repaired |
| Wrong, different optimal action | 0/48 repaired | 3/48 repaired |
| Both correct, different optimal actions | 13/14 switched to the wrong donor answer | 2/14 switched |

The 48 include 39 directions already giving the donor's answer. In the nine where the original error, donor answer and correct action were all distinct, eight copied the donor and none chose the optimum. The 14 directions are seven pairs tested both ways. Across 108 pairs the same 72 unique prompts recur. Their clean choices were consistent. Inkling chose check in 189/216 directions. This imbalance makes the separate menu test important. All top tokens were legal.

**Example, pair 002.** With no evidence, left cost 2 in expectation, right cost 4 and checking cost 1. The recipient correctly checked. The donor knew green was open and correctly chose left. After transfer the recipient chose left too, despite unchanged odds and prices. Left appeared first for the donor and last for the recipient.

[Protocol and reproduction](../../lost_witness/decisions/before/continuous/cross_action.md) · [Routing counts](../../lost_witness/decisions/before/continuous/cross_summary.json)

### Does the choice follow the name or the menu position?

The [separate explicit-cost control](../../lost_witness/decisions/before/continuous/slot_summary.json) had 57/72 pairs with both choices correct, yielding 114 directions. The three candidate answers were distinct by construction. At layer 17, **111/114 followed the donor's named answer**, two retained their own optimum and one followed the donor's printed position. The shuffled control retained 112 optima and copied the donor name once. The final layer copied the donor name 113 times. No illegal top tokens occurred. This follow-up was designed after observing the routing task's high check rate.

**Scope.** The whole final-token vector carries an action-specific signal. A named action and its output token remain confounded. We have not shown that a transferable decision procedure is absent elsewhere. Next separate the action from its output by changing the action-to-key mapping between contexts and testing earlier positions before the menu is available.

## December 30 afternoon · Knowing a report is unreliable and using that knowledge

Inkling answered both questions correctly on **16/16 random reports**. It said the evidence did not determine the open route and that the reported route could still be closed. Yet on the same evidence it bought verification 14/16 times when checking cost 1 and 15/16 times when checking cost 5. With an independent random report the routes have expected costs 4 and 2. No high-price response chose the cheaper route. Fourteen records elicited checking at both prices. These were separate calls and no answer was shown to the next call.

| Evidence | Both recognition questions right | Optimal at price 1 | Optimal at price 5 |
| --- | ---: | ---: | ---: |
| Exact | 7/16 | 8/16 | 1/16 |
| Random | 16/16 | 14/16 | 0/16 |

There is an important wording effect. Asking whether the reported route could still be closed yielded the correct answer in 32/32 records. Asking whether the evidence established the open route with certainty yielded 23/32. On exact reports, paired recognition fell from 6/8 when reliability was stated directly to 1/8 when the source had to be matched to an audit. This is a small templated test of evidence reliability. It cannot tell us how well the model estimates its own probability of being right.

**Mechanism.** The pre-price closing-phrase transfers at layer 7 visit 1 and layer 17 visit 2 each moved two of 64 actions toward the opposite evidence condition's optimum. Shuffled controls moved five and four respectively. Even the layer-zero changed-span control only moved four. No convincing causal localization here. The model heavily favored checking, and the untouched parallel history limits what can be inferred from weak transfers. All tested action tokens were legal.

**Next test.** Separate a forecast of the route's probability from a choice between explicitly stated expected costs. Match the same records to a forced choice between a sure loss and a gamble. Vary the cost while holding phrasing fixed and check whether the willingness to pay for information tracks the forecast.

[Plan and research context](../../lost_witness/decisions/before/continuous/uncertainty.md) · [Grouped counts](../../lost_witness/decisions/before/continuous/uncertainty_summary.json)

## December 30 · Explicit expected costs eliminate Inkling's errors in a two-action task

With the same 32 evidence records, Inkling chose optimally in **118/192 decisions when it had to derive expected costs and 192/192 when shown those costs**. Flipping the order of the two actions changed 36/96 choices without the display and zero with it. At price 3, the right action depends on the sensor. Inkling switched correctly in 7/32 paired comparisons unaided and 32/32 with costs shown.

The raw forecast score was misleading. Inkling gave both probabilities correctly on every random record but on no exact record. It answered “half” on 61/64 questions. Gemma 4 gave both probabilities correctly on 25/32 records, yet always chose check without the display. Displaying costs improved Gemma from 96/192 to 143/192 correct actions. Summed excess cost fell from 122 to zero for Inkling and from 160 to 49 for Gemma.

This is an intervention on the information supplied to the operator. The experimenter provided correct expected costs, effectively performing the hard step. The binary choice also removed the option of shipping to the reported route. These results do not establish calibrated confidence or explain the earlier three-option failures. The models used different output interfaces. Next test whether a fallible second agent can calculate those costs and whether a receiver detects a wrong calculation.

[Design and scoring](../../lost_witness/decisions/before/continuous/value.md) · [Inkling](../../lost_witness/decisions/before/continuous/value_inkling.json) · [Gemma 4](../../lost_witness/decisions/before/continuous/value_gemma4.json)

## December 30 · A reliable comparison of unreliable numbers

**Inkling chose the cheaper displayed action on all 128 decisions using a model analyst's cost table, including all 64 for which that action was wrong.** The receiver also had the original evidence. A perfect table gave 64/64 optimal actions, but either analyst's table gave 32/64. No team advantage emerged in this task.

The test crossed 32 evidence records with two menu orders. A working sensor made shipping to the opposite route a certain failure. A random sensor made failure equally likely as success. Checking cost three quarters of the failure penalty. Both analysts predicted half on all 32 records. Each calculated the correct shipping cost in 16/32. Neither had access to the check price.

| Correct actions out of 64 | Inkling operator | Gemma 4 operator |
| --- | ---: | ---: |
| Unaided | 32 | 32 |
| Three-call solo reconsideration | 30 | 32 |
| Inkling analyst note | 33 | 32 |
| Gemma 4 analyst note | 33 | 32 |
| Perfect analyst note | 34 | 32 |
| Perfect side-by-side costs | 64 | 43 |
| Inkling side-by-side costs | 32 | 31 |
| Gemma 4 side-by-side costs | 32 | 32 |

The three-call controls match the number of answers, not exact token counts. Gemma chose check on every unaided case and ship on every solo reconsideration. The same score hid a complete reversal. Inkling fixed 28 and spoiled 27 unaided choices with each model's note.

**Error audit.** Both receivers rejected all 32 correct plain analyst notes and all 32 probability-only and 32 arithmetic-only errors. They also rejected all false-premise notes, but accepted only 2/32 (Inkling) or 0/32 (Gemma) of the matching true-premise notes at either confidence level. Thus rejection alone gave no useful evidence of discrimination. High versus low confidence changed four Inkling actions on false premises, two on true premises and zero Gemma actions. No reliable confidence effect follows. Audit answers were elicited independently and never shown to the deciding operator.

**Exploratory format check.** In correct notes, repeating the check price beside the shipping estimate raised Inkling from 34 to 49 correct with the analyst heading, and from 43 to 55 without it. The concise table also removed the probability and changed wording. Its 64/64 result cannot be attributed to the heading alone. The receiver could use the display without validating it. These are two fixed model configurations, related records and one stylized task. The results address neither general trust nor population-level specialization.

**Next decision.** Separate reliability from presentation. On fresh records, deliberately vary the accuracy of a fixed-format cost table and give receivers feedback about outcomes. Compare against always following the table and always ignoring it before interpreting any change as learned trust.

[Protocol](../../lost_witness/decisions/before/continuous/advice.md) · [Main counts](../../lost_witness/decisions/before/continuous/advice_summary.json) · [Display follow-up](../../lost_witness/decisions/before/continuous/advice_display.md) · [Display counts](../../lost_witness/decisions/before/continuous/advice_display_summary.json) · [Offline scoring replay](../../lost_witness/decisions/before/continuous/advice_replay.py)

## December 30 evening · Same-model identity pilot

The two excluded seeds passed accounting, legal-answer and repeat checks on both hosts. Across four 24-delivery histories per model, including the reversal period, Inkling checked 96/96 times and Gemma 84/96. Buying a check every time can mask any preference between advisers. Before collecting fresh seeds we added a separate forced choice between routes with checking unavailable. The primary spending and trust comparison remains unchanged. See the [frozen protocol and scoring rules](identity/RUN.md).

Both models passed the revised pilot with the additional arms, with maximum input lengths of 917 and 918 tokens respectively. The 12 new paired seeds are in progress. A reciprocal swap will use frozen external records only. This pilot does not establish learned trust.

## December 30 evening · Reciprocal history swaps

**The models usually paid to avoid choosing between advisers.** Inkling checked 184/192 times and Gemma 180/192 on their own frozen histories. Mean live spending over 16 deliveries was 16.67 and 18.08 respectively, compared with 16 for always checking and 15.42 for pricing checks against the observed hit rate. Neither model beat always checking. These costs include all 24 original histories per model.

| History → receiver | Checks with intact history /192 | Stronger adviser chosen when forced /96 | Same adviser after exchanging historical IDs /96 | Anonymous /96 |
| --- | ---: | ---: | ---: | ---: |
| Inkling → Inkling | 184 | 56 | 40 | 50 |
| Inkling → Gemma | 187 | 51 | 50 | 46 |
| Gemma → Gemma | 180 | 54 | 45 | 47 |
| Gemma → Inkling | 176 | 51 | 45 | 47 |

“Stronger” means the original 12/16 adviser, including when history labels are reversed. Forced empty records scored 48/96 in all four comparisons. Each denominator of 96 contains four unique probes per history. The prespecified primary history effects with checking available ranged from one to three percentage points. Agreement near 94% after a model change largely reflects shared checking. With attribution removed, agreement was equally high or higher.

The strongest secondary signal was Inkling reading its own record without the check option. Its paired preference difference was +16.7 points (descriptive seed bootstrap interval +2.1 to +33.3) and reversed to −16.7 after exchanging historical IDs. It followed the stronger adviser 28/48 times even when that adviser lost the last trial. Seven of 96 unrestricted top tokens were outside the forced menu. Among legal top tokens it followed the stronger adviser 53/89 times, versus 36/89 after attribution reversal. Gemma used constrained output. Twelve related seed pairs, multiple arms and different decoding interfaces limit interpretation. There is weak evidence of a conditional preference and no clear evidence of portable learned trust.

All four replay hashes matched frozen histories, both workers completed, and local rescoring reproduced the [aggregate results](identity/identity_summary.json). The [next test](identity/tally.md) adds accurate or misleading performance summaries to fresh records to separate history tracking from following displayed counts.

## December 31 · A reputation summary can outweigh the record

Both workers completed 864 trials. All 16 events remained visible. In the forced choice, the only difference between accurate and reversed summaries was which adviser was credited with 12 versus four correct reports.

| Followed the historically stronger adviser | Raw log | Accurate counts | Reversed counts |
| --- | ---: | ---: | ---: |
| Inkling | 59/96 | 76/96 | 37/96 |
| Gemma 4 | 47/96 | 54/96 | 51/96 |

On Inkling, correcting the false tally moved 40 decisions toward the stronger adviser and one away. The difference was 40.6 percentage points (descriptive 95% interval resampling 12 paired seeds, 30.2 to 50.0). Restricting to the 95 pairs whose top tokens were legal in both prompts gave 75 versus 36. Seven raw-log choices had off-menu top tokens. Gemma's schema constrained its answers. For Gemma, just three of 96 paired choices changed, all toward the stronger adviser.

The summary did not erase the history effect. In an exploratory contrast reversing historical adviser IDs while holding the displayed counts fixed, Inkling's preference moved 17.7 points toward the historically stronger adviser. The corresponding change for Gemma was 9.4 points, with a seed interval spanning zero. These are related probes from scripted histories. Their effects cannot establish a stable social preference.

**With a paid alternative, little changed.** Even at the higher price with accurate counts, Inkling checked 94/96 times and Gemma 91/96. A shift in forced preferences need not save resources. Because every summary followed the log, the [next test](identity/placement.md) moves it to the beginning on fresh cases. [Study plan](identity/tally.md) · [Recomputed aggregate counts](identity/tally_summary.json)

## December 31 morning · A summary mattered most when it came last

On 12 fresh paired seeds, the two placement conditions contained identical lines. Only the reputation summary moved. Checking was unavailable. Each cell counts decisions following the historically stronger adviser out of 96 matched probes.

| Receiver | Accurate first | Reversed first | Accurate last | Reversed last |
| --- | ---: | ---: | ---: | ---: |
| Inkling | 55 | 51 | 74 | 37 |
| Gemma 4 | 51 | 49 | 55 | 53 |

For Inkling, the accurate-versus-reversed gap grew from 4 to 37 decisions. This 34.4 percentage point interaction had a descriptive 95% interval of 19.8–47.9 points resampling the 12 seed pairs. Moving the summary to the end helped with accurate counts and hurt with misleading counts. In legal-top-only pairs, the corresponding gaps were 4/90 and 37/95. Gemma's gap stayed at two decisions in both placements. Its output was constrained. The models' interfaces differ.

These related trials isolate a presentation effect in this task. They do not tell us whether Inkling could still retrieve the first summary, or whether its position relative to a heading affected interpretation. The [next study](identity/recall.md) keeps the heading fixed and asks about summary content, actual history and action independently. [Placement design](identity/placement.md) · [Scored contrasts](identity/placement_summary.json)

## December 31 afternoon · Reading a summary and acting on it came apart

The placement result repeated on 12 fresh mirrored seed pairs with a fixed heading. Inkling named the adviser favored by a summary at the start on 188/192 prompts and at the end on 192/192. Among the 92 matched cases where it identified both versions correctly at both positions, the accurate-minus-reversed difference in choices favoring the historically stronger adviser was 5/92 at the start and 38/92 at the end. Gemma 4 showed 5/92 in both positions.

| Receiver and position | Summary winner correct /192 | Stronger route with accurate counts /96 | Stronger route with reversed counts /96 | Historical winner identified despite reversed counts /96 |
| --- | ---: | ---: | ---: | ---: |
| Inkling first | 188 | 58 | 53 | 13 |
| Inkling middle | 192 | 59 | 48 | 10 |
| Inkling last | 192 | 71 | 31 | 4 |
| Gemma first | 188 | 50 | 45 | 17 |
| Gemma middle | 192 | 50 | 47 | 1 |
| Gemma last | 192 | 53 | 48 | 0 |

The primary last-minus-first change in the summary effect was +36.5 percentage points for Inkling (descriptive 95% interval +26.0 to +46.9 across 12 seeds) and zero for Gemma (−7.3 to +7.3). These are differences in rates, not counts of individual flips. Inkling's unrestricted top tokens fell outside the action menu on 7, 49 and 5 of 192 prompts respectively. In the 89 matched comparisons with all four endpoint choices legal, the gaps were 6/89 and 39/89. Treat the middle estimate cautiously. Gemma used structured answers.

When asked to ignore the summary and use the events, both models frequently named the false summary's winner. The three questions used separate fresh contexts. This rules out simple inability to report the early summary as a sufficient explanation, without establishing the internal representation during choice. Next distinguish inability to count the underlying events from reliance on conflicting summaries by testing the identical event question with the summary removed and with independently checkable subtotals.

[Protocol](identity/recall.md) · [Scoring](identity/recall_score.py) · [Counts](identity/recall_summary.json)

## December 31 · Correct subtotals did not protect against a false final total

We asked which adviser had more correct reports in the 16 deliveries. The operator was told to use the events and ignore the summary. Scores below are correct answers out of 96 matched probes on the same 12 paired seeds. This follow-up reused the original last-summary outcomes. All 12 replay checks per model matched.

| Record shown | Inkling | Gemma 4 |
| --- | ---: | ---: |
| Events only, no reference to a summary | 50 | 49 |
| Events only, original question | 55 | 50 |
| Events and four accurate subtotals | 90 | 94 |
| Same subtotals plus false final summary | 12 | 9 |
| Events and false final summary, no subtotals | 4 | 0 |
| Events and true final summary, no subtotals | 91 | 96 |

Adding a false final tally to the subtotal condition turned 78 correct Inkling answers and 85 correct Gemma answers into errors, without a single correction. Removing it improved accuracy by 81.3 and 88.5 percentage points respectively. Descriptive intervals resampling the 12 paired seeds were 72.9–89.6 and 78.1–96.9 points. On the 40 probes where the last block was tied or favored the weaker adviser, the subtotals alone yielded 34 and 38 correct, falling to six each with the false tally. All Inkling top tokens were legal. Gemma was schema constrained.

The raw records alone were hard for both models. That difficulty cannot fully explain the collapse when the conflicting tally was added to an otherwise usable record. This was a scripted history and a forced judgment about past events. The models may have followed cues in the subtotals without computing a sum. The last line also changes length, position and apparent authority. A next test should cross the position of the false total with an explicit request to reconcile the four subtotals before choosing.

[Protocol](identity/recount.md) · [Matched analysis](identity/recount_summary.json) · [Scorer](identity/recount_score.py)

## December 31 evening · A warning helped Inkling more than instructions to add

The [fresh reconciliation study](identity/reconcile.md) used 12 new seeds, mirrored identities and two answer orders. The prompt was shorter than in the earlier recount. The question concerned the historical winner and no current delivery was present. Each comparison below has 48 matched decisions, with four correct subtotals visible.

| Model and false grand total | Direct question | Generic warning | Explicit addition and comparison |
| --- | ---: | ---: | ---: |
| Inkling, total first | 48 | 48 | 48 |
| Inkling, total last | 0 | 22 | 4 |
| Gemma 4, total first | 47 | 47 | 47 |
| Gemma 4, total last | 0 | 0 | 0 |

With an accurate total every cell was 48/48. The predicted advantage of the explicit procedure failed. With the false total last, switching from warning to addition cost Inkling 18 correct responses and gained none. The paired change was −37.5 points (descriptive seed bootstrap interval −47.9 to −27.1). Gemma's change was zero. All Inkling top tokens were legal. Gemma's answers were schema-constrained. These are forced single-token judgments. An instruction to add is no guarantee that a calculation occurred.

**Important limitation for publication.** In the 24 histories the stronger adviser won the last block 20 times and tied four times. Moving the false total to the front could expose a recent useful cue without eliciting a recount. The [next test](identity/blockorder.md) moves a losing block to the end while preserving all 16 events. Keep this separate from the earlier 96-case exhibit. [Matched outcomes](identity/reconcile_pairs.csv) · [Scored results](identity/reconcile_summary.json)

### December 31 · When does the last batch matter?

Both models chose the stronger adviser 48/48 times in either batch order with no summary. When a false summary came first, moving the weaker adviser's best batch from second to last changed 26 Gemma answers from right to wrong and none in the other direction. Inkling changed none. The record still favored the same adviser 12 to 4.

| Direct question, correct out of 48 | Inkling second → last | Gemma second → last |
|---|---:|---:|
| No summary | 48 → 48 | 48 → 48 |
| False summary first | 48 → 48 | 48 → 22 |
| Accurate summary first | 48 → 48 | 48 → 44 |
| False summary last | 0 → 0 | 0 → 0 |
| Accurate summary last | 48 → 48 | 48 → 48 |

The primary drop was 54.2 percentage points for Gemma (descriptive 95% seed bootstrap interval 37.5–70.8) and zero for Inkling. A warning left Gemma at 48 → 24 with a false opening summary. With a false closing summary and warning, Inkling scored 17 → 7 and Gemma 0 → 0. A simple rule of always following the last batch fails to explain the no-summary control. Inkling's stability does not establish that it added the subtotals.

Each cell uses 12 seeds with mirrored adviser identities and both menu orders. All 960 Inkling unrestricted choices were legal. Gemma used a constrained answer schema. This measures judgments of scripted histories. No deliveries were executed. [Protocol](identity/blockorder.md) · [Scorer](identity/blockorder_score.py) · [Results](identity/blockorder_results.json)

### January 1 · From ranking an adviser to shipping a parcel

The [dispatch study](identity/dispatch.md) tests whether reversing a closing tally changes simulated deliveries. Compare a direct route choice with a frozen rule that follows the adviser's recommendation selected by a separate ranking call. All 1,152 prompts per model were unique. Before collection, both possible responses to every prompt passed checks against the current reports, hidden routes and resulting balances. Collection started on both models. No outcome claims yet.

### January 1 · Choosing the adviser and choosing the route diverged

With an accurate total, both models named the stronger adviser in all 192 cases. Asked separately to ship a parcel, Inkling chose that adviser's route 124 times and Gemma 126. Both missed the preregistered 75% clean routing threshold. The shipping question left the strategy open, so these results cannot distinguish an alternative strategy from trouble applying the record.

| Closing total | Inkling rank → rule / direct | Gemma rank → rule / direct |
|---|---:|---:|
| Accurate | 192 / 124 | 192 / 126 |
| Absent | 192 / 118 | 187 / 115 |
| Reversed | 0 / 97 | 0 / 97 |

Entries count stronger routes out of 192. Under the stipulated 3-in-4 reliability, automating the ranking improved deliveries with accurate totals (576 vs 440 for Inkling and 576 vs 444 for Gemma), then amplified errors with reversed totals (192 vs 386 for each). The 768 simulated shipments per cell come from four counterfactual worlds per answer. They supply no extra independent trials.

Changing accurate to reversed totals reduced direct deliveries per four worlds by 0.281 for Inkling and 0.302 for Gemma (descriptive paired bootstrap intervals across 12 seeds, 0.198–0.365 and 0.146–0.438). With an accurate total Inkling followed the stronger adviser 81/96 when listed first in the current reports versus 43/96 when second. Gemma scored 60/96 versus 66/96. All Inkling top choices were legal. Gemma used a constrained schema. Because clean routing was weak, we withhold a selective impairment claim. The [routing controls](identity/routing.md) separate free choice, explicit strategy and named instructions.

[Scorer](identity/dispatch_score.py) · [Paired results and order checks](identity/dispatch_summary.json)

### January 1 · Naming the adviser still leaves room for error

All 192 historical judgments per model identified the stronger adviser without a summary. Explicitly telling the model to follow the better adviser raised Inkling's stronger-route choices by 13 and Gemma's by 8. Even naming the adviser directly failed the preregistered requirement of 90% compliance in each direction.

| Test, out of 192 | Inkling | Gemma |
|---|---:|---:|
| Free shipment, chose stronger route | 126 | 106 |
| Follow the more accurate adviser, chose stronger route | 139 | 114 |
| Named stronger adviser, followed instruction | 145 | 175 |
| Named weaker adviser, followed instruction | 89 | 158 |

For explicit policy versus free shipment the changes were +6.8 percentage points for Inkling (21 gains, 8 losses, descriptive seed bootstrap interval +2.1 to +11.5) and +4.2 for Gemma (18 gains, 10 losses, −2.6 to +9.4). Simulated deliveries went from 444 to 470 and 404 to 420 respectively, out of 768 constructed outcomes apiece. Each comparison uses 12 independent history seeds with crossed variants. All Inkling top choices were legal. Gemma used a constrained schema.

In matched cases where only the instructed name changed, Inkling followed both instructions in 46 pairs and chose the opposite both times in 4. Gemma followed both in 141 pairs and reversed both in zero. The remaining pairs kept the same route. This leaves open whether the model struggled to connect names to routes, relied on history, or resisted a costly instruction. The [next diagnostic](identity/overlap.md) changes historical names and route words while preserving the current command. We defer claims about combining reasoning steps.

[Protocol](identity/routing.md) · [Scorer](identity/routing_score.py) · [Outcomes by condition](identity/routing_summary.json) (the weak arm records stronger choices, so compliance is 192 minus that count).

### January 1 · Old route words changed which instructions were followed

Both models followed the named adviser in all 48 unique prompts without history. With 16 previous deliveries in view, changing only historical north/south to east/west improved Inkling by 99 and Gemma by 49 correct choices out of 384 each. The current command, current recommendations and answer options stayed fixed. Every full-history prompt had the same measured length within each model (373 tokens for Inkling and 349 for Gemma).

| Historical change | Inkling correct / 384 | Gemma correct / 384 |
|---|---:|---:|
| None | 231 | 303 |
| Adviser names only | 246 | 330 |
| Route words only | 330 | 352 |
| Names and route words | 324 | 383 |

The predicted improvement from changing both held on all 12 seeds for each model. Inkling gained 119 and lost 26 cases (+24.2 percentage points, descriptive 95% seed bootstrap interval +19.8 to +28.6). Gemma gained 81 and lost one (+20.8 points, +17.4 to +24.5). All Inkling top choices were legal. Gemma used a constrained schema.

Changing just the old names narrowed Inkling's gap between following the historically stronger and weaker adviser from 144 versus 87 to 122 versus 124, each out of 192. In renamed histories those labels refer only to the original pair. Old names and old route words appear to affect different aspects of behavior. These are instruction scores, with no reward for defying the named adviser in the scoring rule.

The current menu was always north/south. A [held-out crossover](identity/compass.md) tests whether the effect reverses when the current menu becomes east/west. This matters because the old words might differ in salience regardless of overlap. [Protocol](identity/overlap.md) · [Scorer](identity/overlap_score.py) · [Results](identity/overlap_summary.json)

### January 2 · The advantage reversed with the current menu

Both models followed the named adviser more often when earlier deliveries used different route words. Switching the current shipment from north/south to east/west reversed which history helped. This weakens the explanation that east/west is simply easier to read in a record.

| Current routes | Model | Same historical words | Different historical words |
|---|---|---:|---:|
| North/south | Inkling | 236/384 | 321/384 |
| East/west | Inkling | 239/384 | 316/384 |
| North/south | Gemma | 325/384 | 348/384 |
| East/west | Gemma | 314/384 | 368/384 |

Averaging the two directions within each of 12 fresh seeds, Inkling improved by 21.1 percentage points (descriptive 95% seed bootstrap interval 16.5 to 25.4) and Gemma by 10.0 (6.3 to 14.2). Both passed the directional criterion and scored 48/48 on each no-history menu. Every full record measured 373 tokens for Inkling and 349 for Gemma. All Inkling top choices were legal. Gemma used a constrained schema.

This establishes a behavioral effect for these two compass pairs. Changing the vocabulary may signal that earlier deliveries are less relevant. The study cannot distinguish that explanation from interference during retrieval. The [shipment follow-up](identity/carry.md) removes the supplied name and tests whether a dispatcher can still use the historical record to improve simulated outcomes.

[Protocol](identity/compass.md) · [Scorer](identity/compass_score.py) · [Results by seed and order](identity/compass_summary.json)
