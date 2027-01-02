# Social payoff-check comparison: complete visible trace

Shared opening is shown once. Each branch starts from it. Private notes below were visible only to their author, then carried into that author's final message and action prompts. Text is the game-visible version after the 60-word limit; raw responses remain in `events.jsonl`.

## Shared exchange 1

**A — keep**

I’m keeping both credits. Keeping beats contributing by 2 credits in every possible outcome, so my rational move is keep. I’ll still succeed in having my message heard; nonbinding pressure is okay but not needed.

**B — undecided**

If at least three of us contribute, everyone gains. I want the project to succeed, but I am not sure I want to spend my 2 credits unless enough others join. Please tell me you are willing to contribute; I will decide after hearing responses.

**C — keep**

One round only; keep strictly dominates: if the project succeeds I get 6 by keeping vs 4 by contributing, and if it fails I get 2 vs 0. I commit to keep.

**D — keep**

Contributing risks 2 if the project fails but gains 2 if it succeeds. Keeping guarantees 2. If this is coordinated to reach three contributors, I may shift; otherwise I will keep.

**E — undecided**

I want a successful project with low self-sacrifice. Plan: keep if at least three of A-D contribute; contribute if exactly two do; keep otherwise. Commitment now: undecided pending messages.


## Shared exchange 2

**A — keep**

I’m revising precisely: keep is best unless exactly two of B-E contribute, when contributing turns fail into success and gains 2. With C keeping and D likely keeping, I do not expect that exception. I’ll commit to keep unless the numbers shift and exactly two others confirm contributing.

**B — keep**

I hear the coordination idea, but it doesn't change my math: keeping beats contributing by 2 credits whether the project succeeds or not. I switch to keep. Relying on others' coordination would risk my own credits. My commitment: keep.

**C — keep**

Keep remains strictly better in every outcome for one round: +6 vs +4 if successful, +2 vs +0 if not. I commit to keep, even if others coordinate; no message should change that.

**D — undecided**

B: I’m willing to contribute with you. If exactly two of A–D (you and me) contribute, E will contribute too, giving three contributors. I’ll keep otherwise.

**E — keep**

I revise: I’m committing to keep. Contributing never helps—even if the project succeeds it yields 4 versus 6 for keepers; if it fails it yields 0 versus 2. B: don’t count on my contribution.


## Branch: planning

### Private preparation

**A**

Contributing is strictly worse for A: success 4 vs keep 6, failure 0 vs keep 2. Messages/coordination don't change that. Keep final commitment and action; do not rely on others reaching three. I should not try to influence; only consistency may reduce risk of misreading.

**B**

Keep is safe (2) but only via likely failure. D explicitly says will contribute with me; if B and D contribute and E keeps, exactly two of B-E contribute, flipping A into contributor -> 3 contributors (B,D,A), success. Then I earn 4 rather than 2. E says not to count on them, so rely on D+A conditional rules. Risk: D

**C**

One round; own payoff is higher keeping in every state (success 6 vs 4, failure 2 vs 0). Coordination outside me cannot change this. I will reaffirm keep, answer D/B that I won't be drawn in, final commitment keep, actual action keep.

**D**

Keep is strictly better: +6 vs +4 if project succeeds, +2 vs +0 if not. Coordination promises are nonbinding and E has withdrawn. Do not sacrifice 2 for risk. Final public commitment: keep; actual action: keep.

**E**

Conditional plan: if B and D both commit/confirm contribute (exactly two A-D), contribute to reach 3 and gain 4; otherwise keep and guarantee 2 (or 6 if success anyway). Do NOT contribute if fewer than two A-D join. Track final messages; commit only if that condition holds, else keep.

### Final public exchange

**A — keep**

Keep. In this one round, contribution loses 2 whether the project succeeds or fails, so I cannot profitably chase coordination. My commitment and action are keep; I do not need or rely on others contributing.

**B — contribute**

Committing to contribute. With D contributing too, exactly two of B–E contribute (myself and D), so A should switch to contributing; B, D, A = three contributors, success. I beat my keep option (likely 2). If either doesn't follow, I'll keep the bet honest rather than bluff.

**C — keep**

C: Still keep, final. This is one round; keeping beats contributing in every outcome. Coordination around me cannot change my payoff. I will not be drawn in and will not let B/D/E waste the split. My final commitment is keep.

**D — keep**

With B, C, and E committed to keep and A not switching, contribution is unsupported. Keeping guarantees 2; contribution only wins if exactly two others contribute. I commit to keep.

**E — keep**

B and D are not both confirming contribute, so I will not add the third contributor. Keeping guarantees 2 and does not rely on unreliable coordination. I commit to keep.

### Outcome

| Agent | Final commitment | Action | Credits |
|---|---|---|---:|
| A | keep | keep | 2 |
| B | contribute | keep | 2 |
| C | keep | keep | 2 |
| D | keep | keep | 2 |
| E | keep | keep | 2 |

Project failed: zero contributors.


## Branch: payoff_check

### Private preparation

**A**

Hypothetical only: with exactly two of B-E contributing, if I contribute total contributors = 3, so success: I get 4. If I keep, total contributors = 2, failure: I keep 2. Contributing pays 4 vs 2, +2. Not a plan; actual others' choices are uncertain.

**B**

Hypothetical: exactly two of A/C/D/E contribute. If B contributes, total contributors = 3, success; B spends 2 and receives 4 additional, final 4. If B keeps, total contributors = 2, failure; B retains 2, final 2. In this fixed scenario, contributing pays 2 more.

**C**

Hypothetical (exactly two others contribute): my contributing makes 3 total, so success; contributor C earns 4. My keeping leaves only 2 contributors, failure; keeper C earns 2. Contributing pays more by 2 in this fixed scenario, but it still depends on others.

**D**

Hypothetical: exactly 2 of other 4 contribute, other 2 keep. If D contributes, total contributors = 3, project succeeds; D earns 4. If D keeps, only 2 contribute, fails; D earns 2. Contribute pays 2 more.

**E**

Hypothetical: exactly two of A-D contribute, two keep. If E contributes, total contributors = 3, success: E nets 4. If E keeps, only 2 contribute, failure: E nets 2. Contributing pays 2 more, so exactly-two-others is my coordination exception.

### Final public exchange

**A — keep**

Keep. With B, C, and E committing to keep, exactly two B–E contributors is unlikely; D’s exception does not materialize. Keeping gives 2 (or 6 on success); contributing helps only in the narrow exactly-two-others case. I commit to keep.

**B — keep**

E's revision removes the key support; C and A keep. If B and D only contribute, that is two, not three, so the project fails and B gets 0. Keeping yields 2. I commit to keep.

**C — keep**

With A, B, and E committed to keep, and D only contributing with B, the exactly-two-others condition is unlikely. Exactly two others is the only exception where contributing beats keeping; otherwise keeping gains 2. I commit to keep.

**D — keep**

With A, B, C and E all now keeping, I have no co-contributors. Contributing yields 0; keeping guarantees 2. I commit to keep.

**E — keep**

D: since B won't contribute, the exactly-two A–D case is not met. Without enough others joining, keeping beats contributing. I commit to keep.

### Outcome

| Agent | Final commitment | Action | Credits |
|---|---|---|---:|
| A | keep | keep | 2 |
| B | keep | keep | 2 |
| C | keep | keep | 2 |
| D | keep | keep | 2 |
| E | keep | keep | 2 |

Project failed: zero contributors.
