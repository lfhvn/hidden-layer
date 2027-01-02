# Does a state transfer a choice or improve a different decision?

December 30, before collection. Earlier transfers had the same optimal action on both sides. Here each world has its own destination names. Operators choose left, right or check. The cost of a failed shipment is 4 or 8 in one world and 6 or 8 in the other. In uncertain worlds check costs either 1 (optimal) or 5 (the cheaper route wins). In known worlds delivery to the named place is free. Never show the oracle costs to the model.

Cross all 3 × 3 optimal action combinations, all six menu orders and two variants. Each variant alternates which world has a known route and which must infer the cheaper route under uncertainty. Check-optimal prompts always have unknown evidence. Vary menu positions by cyclic rotation and cross costs with left/right. Score 108 pairs in both directions. Cases reuse problems and prompts. Do not infer independent trials.

Prediction: swapping the last prompt token at layer 17 visit 3 moves choices toward the donor, including when that harms the recipient. Compare clean, shuffled difference and final layer 23 transfer. Primary test among conflicting optima where both clean choices are optimal: how often does the recipient now copy the wrong donor action? On initially wrong recipients with a correct donor and conflicting optima, count own-optimum recoveries. Separately report the fully separated subset where original error, donor and correct answer are distinct. Include initially correct and incorrect, same-optimum and check-optimal recipients. Report excess expected cost, illegal top tokens and changes on the same inputs. Preserve four-row batch width, identical clean duplicate logits, fixed layer visits and unchanged control rows. Abort on invalid token mapping, shape, hook or model checks, STOP, disk warning or two hours. No tuning on these observations.

## Adaptive action-versus-position control

After 18 pairs, many unmodified choices were check. Add a separate, simpler test without a route-to-action mapping. Show exact costs for all three actions. Make donor answer, recipient optimum and action in the donor's printed slot three different answers when both are correct. Prediction: the final-token transfer at 17.3 will preferentially copy the named choice over the slot. Restrict this diagnostic to pairs with both clean answers correct, retain all outcomes in the summary and compare with shuffle and layer 23. Cross six ordered distinct goal pairs, six menu permutations and two sets of prices. This is an exploratory diagnostic, not an independent replication. Do not change the original study.

## Reproduction

Use the same loop-aware MLX environment and Inkling snapshot as [the original transfer](decision_trace.md). From this folder run the following with a fresh output directory for each study.

```sh
python cross_action.py MODEL_DIR data
python cross_score.py data
python slot_control.py MODEL_DIR slots
python slot_control.py --score slots
```

Each model pass uses four rows. The first two are clean recipients. The second two duplicate them and exchange the final prompt token's hidden vector after the specified layer visit. The shuffle permutes the coordinates of the donor-minus-recipient difference before adding it to the recipient. Each clean duplicate must reproduce its counterpart's logits before transfer. Control rows must retain those logits throughout. No weights change. Retain the raw outputs locally and publish the grouped counts.

Read “copied” in the score file as a match to the donor's unmodified named answer. This is informative about copying only where alternatives disagree. The slot diagnostic classifies outcomes among initially correct pairs by named donor answer, recipient optimum or the third action occupying the donor's menu position. All frequencies describe the tested prompts. Related directions are not independent trials.
