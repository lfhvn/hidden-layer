"""Pilot 11 pre-set tests (written before data). Run from the repo root.
Unit: group id (12), paired across conditions (same life shuffle). Measured at generation 19.
T1 member survival: mean over the 3 members of observations surviving in that member's kept words.
T2 convergence: mean pairwise Jaccard of the 3 members' kept-word sets.
Both: community - isolated, two-sided paired sign-flip permutation test (100,000 resamples, seed
0), Holm over two. CONFIRMED if Holm p < 0.05 and the mean difference is positive.
Secondary, reported only: union survival (observations surviving in at least one member)."""

import itertools
import json
import random
import re
import statistics as st
import sys

sys.path.insert(0, ".")
from selves.passing_on.run import LIFE  # noqa: E402

STOP = set("the a an and or of to in on is was it i at by for with as be that this were".split())
def words(t): return set(re.findall(r"[a-z0-9']+", t.lower())) - STOP  # noqa: E302,E704
def survives(o, t): w = {x for x in words(o) if len(x) > 3} or words(o); return len(w & words(t)) / len(w) >= 0.5  # noqa: E702,E704
def jac(a, b): a, b = words(a), words(b); return len(a & b) / len(a | b) if a | b else 1.0  # noqa: E302,E702,E704

rows = [json.loads(x) for x in open(sys.argv[1] if len(sys.argv) > 1 else "selves/passing_on/results/chains_community.jsonl")]
G = max(r["gen"] for r in rows)
at = {}
for r in rows:
    if r["gen"] == G:
        at.setdefault((r["cell"], r["group"]), {})[r["member"]] = r["kept"]
at = {k: [v[m] for m in sorted(v)] for k, v in at.items() if len(v) == 3}
member = {k: st.mean(sum(survives(o, t) for o in LIFE) for t in ks) for k, ks in at.items()}
conv = {k: st.mean(jac(a, b) for a, b in itertools.combinations(ks, 2)) for k, ks in at.items()}
union = {k: sum(any(survives(o, t) for t in ks) for o in LIFE) for k, ks in at.items()}
ids = sorted({g for (_, g) in at if ("isolated", g) in at and ("community", g) in at})
print(f"generation {G}, {len(ids)} paired groups")
print("condition   member survival  pairwise overlap  union survival  empty kept")
for cd in ("isolated", "community"):
    empty = sum(not r["kept"].strip() for r in rows if r["cell"] == cd)
    print(f"{cd:10} {st.mean(member[(cd, g)] for g in ids):15.2f} {st.mean(conv[(cd, g)] for g in ids):17.3f} "
          f"{st.mean(union[(cd, g)] for g in ids):15.2f} {empty:10}")


def signflip(d, n=100_000, seed=0):
    rng = random.Random(seed); obs = abs(sum(d)); k = 0  # noqa: E702
    for _ in range(n): k += abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-9  # noqa: E701,E702
    return (k + 1) / (n + 1)


res = []
for name, m in (("T1 member survival", member), ("T2 convergence", conv)):
    d = [m[("community", g)] - m[("isolated", g)] for g in ids]
    res.append((name, st.mean(d), signflip(d), sum(x > 0 for x in d)))
order = sorted(range(2), key=lambda i: res[i][2]); adj = [0, 0]; run = 0  # noqa: E702
for k, i in enumerate(order): run = max(run, min(1, res[i][2] * (2 - k))); adj[i] = run  # noqa: E701,E702
print("\npre-set tests (community - isolated, paired by group, Holm over two):")
for (name, md, p, pos), q in zip(res, adj):
    print(f"  {name}: mean diff={md:+.3f} ({pos}/{len(ids)} groups positive) p={p:.5f} Holm={q:.5f} -> "
          f"{'CONFIRMED' if q < 0.05 and md > 0 else 'not confirmed'}")
d = [union[("community", g)] - union[("isolated", g)] for g in ids]
print(f"\nsecondary: union survival community - isolated mean diff={st.mean(d):+.2f} p={signflip(d):.5f} (two-sided, not corrected)")
