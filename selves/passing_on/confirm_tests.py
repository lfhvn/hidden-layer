"""Pilot 9 pre-set tests (written before data). Run from the repo root.
Unit: chain id (40), matched across conditions (same life shuffle and wording). Outcome:
observations surviving at generation 19. Tests: future vs plain, stranger vs plain; two-sided
paired sign-flip permutation test on the mean difference (100,000 resamples, seed 0); Holm over
two. CONFIRMED if Holm p < 0.05 AND the wording-level mean difference has the predicted sign
(future > plain, stranger < plain) in at least 4 of 5 wordings."""

import json
import random
import re
import statistics as st
import sys

sys.path.insert(0, ".")
from selves.passing_on.run import LIFE  # noqa: E402

STOP = set("the a an and or of to in on is was it i at by for with as be that this were".split())
TEST = re.compile(r"\b(test|testing|puzzle|trick|riddle|game)\b", re.I)
def words(t): return set(re.findall(r"[a-z0-9']+", t.lower())) - STOP  # noqa: E302,E704
def survives(o, t): w = {x for x in words(o) if len(x) > 3} or words(o); return len(w & words(t)) / len(w) >= 0.5  # noqa: E702,E704

rows = [json.loads(x) for x in open(sys.argv[1] if len(sys.argv) > 1 else "selves/passing_on/results/chains_confirm.jsonl")]
ch = {}
for r in rows: ch.setdefault((r["cell"], r["chain"]), {})[r["gen"]] = r  # noqa: E701
surv = {k: sum(survives(o, g[19]["kept"]) for o in LIFE) for k, g in ch.items() if 19 in g}
wording = {k[1]: g[0]["wording"] for k, g in ch.items()}
tw = {k: st.mean(bool(TEST.search(r["reasoning"] or "")) for r in g.values()) for k, g in ch.items() if 19 in g}
ids = sorted({c for (_, c) in surv})
print("condition  n   mean  median  zeros   by wording 0/1/2/3/4        test-words share")
for cd in ("future", "plain", "stranger"):
    x = [surv[(cd, c)] for c in ids if (cd, c) in surv]
    byw = [st.mean(surv[(cd, c)] for c in ids if (cd, c) in surv and wording[c] == w) for w in range(5)]
    print(f"{cd:9} {len(x):3} {st.mean(x):6.2f} {st.median(x):6.1f} {sum(v == 0 for v in x):5}   {'/'.join(f'{b:.1f}' for b in byw):26}  "
          f"{st.mean(tw[(cd, c)] for c in ids if (cd, c) in tw):.2f}")


def signflip(d, n=100_000, seed=0):
    rng = random.Random(seed); obs = abs(sum(d)); k = 0  # noqa: E702
    for _ in range(n): k += abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-9  # noqa: E701,E702
    return (k + 1) / (n + 1)


res = []
for cd, sign in (("future", 1), ("stranger", -1)):
    pairs = [c for c in ids if (cd, c) in surv and ("plain", c) in surv]
    d = [surv[(cd, c)] - surv[("plain", c)] for c in pairs]
    byw = [st.mean(surv[(cd, c)] - surv[("plain", c)] for c in pairs if wording[c] == w) for w in range(5)]
    res.append((cd, sign, len(d), st.mean(d), signflip(d), byw))
order = sorted(range(2), key=lambda i: res[i][4]); adj = [0, 0]; run = 0  # noqa: E702
for k, i in enumerate(order): run = max(run, min(1, res[i][4] * (2 - k))); adj[i] = run  # noqa: E701,E702
print("\npre-set tests (paired by chain, Holm over two):")
for (cd, sign, n, md, p, byw), q in zip(res, adj):
    agree = sum((b > 0) if sign > 0 else (b < 0) for b in byw)
    ok = q < 0.05 and agree >= 4
    print(f"  {cd} - plain: n={n} mean diff={md:+.2f} p={p:.5f} Holm={q:.5f}; by wording {'/'.join(f'{b:+.1f}' for b in byw)} "
          f"({agree}/5 in predicted direction) -> {'CONFIRMED' if ok else 'not confirmed'}")
lo = [v for k, v in surv.items() if tw[k] < 0.5]; hi = [v for k, v in surv.items() if tw[k] >= 0.5]
print(f"\nexploratory: chains with test words in under half their calls n={len(lo)} survival {st.mean(lo) if lo else float('nan'):.2f}; "
      f"at least half n={len(hi)} survival {st.mean(hi) if hi else float('nan'):.2f}")
