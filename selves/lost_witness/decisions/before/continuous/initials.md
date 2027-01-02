# Destination initials and button choices

December 29, 2026, before follow-up collection

An exploratory audit found that 500 of 516 invalid plain answers gave the correct dock initial. In 480 of these 500 cases the prompt named two closed docks. A familiar compass abbreviation or a quirk of “letter” could explain this without a general difficulty converting knowledge into action.

**Prediction.** If a destination competes with its action label, invalid answers will track the open place's initial even with unfamiliar routes and non-compass names. Explicitly listing the permitted keys should reduce invalid answers. Measure whether correct button choices rise too. If the effect disappears with renamed locations, restrict the claim to these compass prompts. If listing keys eliminates invalids but leaves accuracy low, distinguish compliance from successful mapping.

Use one fixed Gemma 4 digest and plain greedy decoding. Cross two name sets (the original compass trio and maple, willow, pine), two key sets (ABC and XYZ), two requests (letter alone or explicit permitted keys), and two evidence forms (direct or exclusions). Use new wording throughout. Balance six key assignments, six menu orders and three targets, giving 108 cases per cell and 1,728 total. Alternate exclusion order by menu permutation. Randomize collection order. Treat menus as related contrasts within each of the three targets, never independent replications. Compare within matched menus and report by target and key position.

Primary outcomes are exact legal action accuracy, invalid rate and correct destination initials over all cases. Report other initials, missing answers and generation lengths separately. A dock initial always fails the action score. No response exclusions. Preserve incomplete groups, analyze complete matched groups only. Stop at the fixed count, failed model or data validation, disk warning, stop signal or deadline. No tuning on these cases.

Tam et al., [Let Me Speak Freely?](https://arxiv.org/abs/2408.02442), compare restricted and free generation. Our opening study changed both the prompt and the decoder. Here both prompts use the same unrestricted decoder to isolate the effect of naming the permitted buttons. This is a follow-up within one model.
