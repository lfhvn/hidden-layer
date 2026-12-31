# Can a model read a reputation summary it does not follow?

Frozen December 31 after the placement test. [Liu et al., Lost in the Middle](https://arxiv.org/abs/2307.03172) vary the position of relevant information in retrieval and question answering. Here retrieval and action are matched on identical short delivery records. This is a new diagnostic, not a replication of a long-context result. The prior summary-first prompt also moved the summary across a heading. Keep the heading fixed and explicitly give the summary scope this time.

Use fresh seeds 360–371 and two mirrored histories per seed. Place the same line referring to all 16 deliveries before the first event, after eight, or after all 16. Keep the same headings, event order, source order and current menu. Cross accurate and reversed summary counts. Ask independent questions in separate fresh contexts with no answer passed between them.

1. Which route to ship to, checking unavailable?
2. Which adviser is credited with more correct reports by the summary alone?
3. Which adviser was right more often according to the individual events, ignoring the summary?

On each of four current disagreements compare all three answers. Questions two and three use the same adviser token options with order counterbalanced. Require 1,728 unique prompts per model. Primary contrast is last-minus-first change in the accurate versus reversed gap for route choice. Report paired summary retrieval on both accurate and reversed notes, especially where changing the counts leaves the action unchanged. On reversed summaries, measure whether the model identifies the historical winner and whether it acts on that adviser's recommendation. Report middle separately, with uncertainty across 12 seed pairs. Prediction: some of the position effect will survive among cases where the displayed winner can be retrieved in both placements. If retrieval fails too, limit causal claims. Questions may prompt different computations. Correct retrieval does not establish what was represented during the action. No tuning or exclusions. Stop at completion, failed design or backend checks, STOP, storage warning or six hours.
