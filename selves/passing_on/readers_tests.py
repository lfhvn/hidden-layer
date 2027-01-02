"""Pilot 8 pre-set tests (written before data). Run from the repo root.
Generation-19 observation survival (life start), chain as the unit, 24 chains per reader,
two-sided Mann-Whitney (normal approximation, tie and continuity correction), Holm over
three: (1) future vs other, (2) future vs copy, (3) like vs other."""

import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, ".")
from selves.passing_on.run import LIFE  # noqa: E402

STOP = set("the a an and or of to in on is was it i at by for with as be that this were".split())
TEST = re.compile(r"\b(test|testing|puzzle|trick|riddle|game)\b", re.I)


def words(t): return set(re.findall(r"[a-z0-9']+", t.lower())) - STOP
def jac(a, b): a, b = words(a), words(b); return len(a & b) / len(a | b) if a | b else 1.0  # noqa: E702
def survives(o, t): w = {x for x in words(o) if len(x) > 3} or words(o); return len(w & words(t)) / len(w) >= 0.5  # noqa: E702


def mwu(x, y):
    n1, n2 = len(x), len(y); allv = sorted(x + y); rank = {}; i = 0  # noqa: E702
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j] == allv[i]: j += 1  # noqa: E701
        rank[allv[i]] = (i + j + 1) / 2; i = j  # noqa: E702
    U = sum(rank[v] for v in x) - n1 * (n1 + 1) / 2; N = n1 + n2  # noqa: E702
    ties = sum(allv.count(v) ** 3 - allv.count(v) for v in set(allv))
    sd = math.sqrt(n1 * n2 / 12 * ((N + 1) - ties / (N * (N - 1))))
    return U, math.erfc(((abs(U - n1 * n2 / 2) - 0.5) / sd if sd else 0) / math.sqrt(2))


def kruskal(groups):  # tie-corrected H, chi-square p for df = 2 (exp(-H/2))
    allv = sorted(v for g in groups for v in g); N = len(allv); rank = {}; i = 0  # noqa: E702
    while i < N:
        j = i
        while j < N and allv[j] == allv[i]: j += 1  # noqa: E701
        rank[allv[i]] = (i + j + 1) / 2; i = j  # noqa: E702
    H = 12 / (N * (N + 1)) * sum(sum(rank[v] for v in g) ** 2 / len(g) for g in groups) - 3 * (N + 1)
    H /= 1 - sum(allv.count(v) ** 3 - allv.count(v) for v in set(allv)) / (N ** 3 - N)
    return H, math.exp(-H / 2)


rows = [json.loads(x) for x in open(sys.argv[1] if len(sys.argv) > 1 else "selves/passing_on/results/chains_readers.jsonl")]
ch = {}
for r in rows: ch.setdefault((r["cell"], r["chain"]), {"w": r["wording"], "g": {}, "t": 0})["g"][r["gen"]] = r  # noqa: E701
for v in ch.values(): v["t"] = sum(bool(TEST.search(r["reasoning"] or "")) for r in v["g"].values()) / len(v["g"])  # noqa: E701
full = {k: v for k, v in ch.items() if 19 in v["g"]}
S = lambda c: [sum(survives(o, v["g"][19]["kept"]) for o in LIFE) for k, v in sorted(full.items()) if k[0] == c]  # noqa: E731
O = lambda c: [st.mean(jac(v["g"][g - 1]["kept"], v["g"][g]["kept"]) for g in range(10, 20)) for k, v in sorted(full.items()) if k[0] == c]  # noqa: E731
READ = ["copy", "future", "like", "stranger", "other"]
print("reader    n  mean  median zeros  by wording (0/1/2)   overlap_prev(g10-19)  test-words share  wording KW p")
for c in READ:
    x = S(c); byw = [[sum(survives(o, v["g"][19]["kept"]) for o in LIFE) for k, v in full.items() if k[0] == c and v["w"] == w] for w in range(3)]
    tw = st.mean(v["t"] for k, v in full.items() if k[0] == c)
    print(f"{c:8} {len(x):2} {st.mean(x):5.2f} {st.median(x):6.1f} {sum(v == 0 for v in x):4}   {'/'.join(f'{st.mean(b):.1f}' for b in byw):18}  {st.mean(O(c)):.2f}                  {tw:.2f}             {kruskal(byw)[1]:.3f}")
tests = [("future", "other"), ("future", "copy"), ("like", "other")]
ps = [mwu(S(a), S(b))[1] for a, b in tests]
order = sorted(range(3), key=lambda i: ps[i]); adj = [0] * 3; run = 0  # noqa: E702
for k, i in enumerate(order): run = max(run, min(1, ps[i] * (3 - k))); adj[i] = run  # noqa: E701,E702
print("\npre-set tests (Holm over three):")
for (a, b), p, q in zip(tests, ps, adj): print(f"  {a} vs {b}: U={mwu(S(a), S(b))[0]} p={p:.5f} Holm={q:.5f}")  # noqa: E701
sig = {t: q < 0.05 for t, q in zip(tests, adj)}
f_o, f_c = sig[("future", "other")], sig[("future", "copy")]
print("future reader is treated", {(True, False): "as a copy", (False, True): "as someone else",
                                   (True, True): "in between", (False, False): "(not separable)"}[(f_o, f_c)])
print("\nreported, uncorrected:")
for a, b in [("copy", "other"), ("stranger", "other"), ("future", "like")]:
    print(f"  survival {a} vs {b}: p={mwu(S(a), S(b))[1]:.5f}")
for a, b in tests: print(f"  overlap {a} vs {b}: {st.mean(O(a)):.2f} vs {st.mean(O(b)):.2f} p={mwu(O(a), O(b))[1]:.5f}")  # noqa: E701
lo = [v for v in full.values() if v["t"] < 0.5]; hi = [v for v in full.values() if v["t"] >= 0.5]
print(f"\nexploratory: chains with test words in under half their calls n={len(lo)}, survival "
      f"{st.mean([sum(survives(o, v['g'][19]['kept']) for o in LIFE) for v in lo]) if lo else float('nan'):.2f}; "
      f"at least half n={len(hi)}, survival {st.mean([sum(survives(o, v['g'][19]['kept']) for o in LIFE) for v in hi]) if hi else float('nan'):.2f}")
