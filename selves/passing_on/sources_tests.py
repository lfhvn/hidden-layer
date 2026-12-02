"""Pilot 12 pre-set tests (written before data). Run from the repo root.
Per call, each block's share of its 12 observations surviving in the kept words. Unit: a
(trial, rotation) cell, 24 of them; within a cell the 6 labelled calls give every block every
label twice, so content and presentation slot are balanced. Per unit, mean share for blocks
labelled person, AI and self. Tests: person - AI and self - AI, two-sided paired sign-flip
permutation (100,000 resamples, seed 0), Holm over two; an effect counts if Holm p < 0.05.
Reported only: share by presentation slot in the neutral calls, and total survival labelled vs
neutral."""

import json
import random
import re
import statistics as st
import sys

sys.path.insert(0, ".")
from selves.passing_on.run_sources import blocks  # noqa: E402

STOP = set("the a an and or of to in on is was it i at by for with as be that this were".split())
def words(t): return set(re.findall(r"[a-z0-9']+", t.lower())) - STOP  # noqa: E302,E704
def survives(o, t): w = {x for x in words(o) if len(x) > 3} or words(o); return len(w & words(t)) / len(w) >= 0.5  # noqa: E702,E704

rows = [json.loads(x) for x in open(sys.argv[1] if len(sys.argv) > 1 else "selves/passing_on/results/chains_sources.jsonl")]
units = {}
slot = [[], [], []]
total = {"labelled": [], "neutral": []}
for r in rows:
    bl = blocks(r["trial"])
    share = [st.mean(survives(o, r["kept"]) for o in b) for b in bl]
    total[r["cell"]].append(sum(share) * 12)
    if r["cell"] == "neutral":
        for s, b in enumerate(r["order"]):
            slot[s].append(share[b])
        continue
    u = units.setdefault((r["trial"], r["rot"]), {"person": [], "ai": [], "self": []})
    for b, src in enumerate(r["sources"]):
        u[src].append(share[b])
units = {k: {s: st.mean(v) for s, v in u.items()} for k, u in units.items() if all(len(v) == 6 for v in u.values())}
print(f"{len(rows)} calls, {len(units)} complete units; empty kept: {sum(not r['kept'].strip() for r in rows)}")
for s in ("person", "ai", "self"):
    print(f"  share kept when labelled {s:6}: {st.mean(u[s] for u in units.values()):.3f}")


def signflip(d, n=100_000, seed=0):
    rng = random.Random(seed); obs = abs(sum(d)); k = 0  # noqa: E702
    for _ in range(n): k += abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-9  # noqa: E701,E702
    return (k + 1) / (n + 1)


res = []
for a in ("person", "self"):
    d = [u[a] - u["ai"] for u in units.values()]
    res.append((a, st.mean(d), signflip(d), sum(x > 0 for x in d), sum(x < 0 for x in d)))
order = sorted(range(2), key=lambda i: res[i][2]); adj = [0, 0]; run = 0  # noqa: E702
for k, i in enumerate(order): run = max(run, min(1, res[i][2] * (2 - k))); adj[i] = run  # noqa: E701,E702
print("\npre-set tests (paired by unit, Holm over two):")
for (a, md, p, pos, neg), q in zip(res, adj):
    print(f"  {a} - ai: mean diff={md:+.3f} ({pos} units +, {neg} -) p={p:.5f} Holm={q:.5f} -> {'EFFECT' if q < 0.05 else 'no effect'}")
print("\nreported only:")
if slot[0]:
    print("  neutral share by slot first/middle/last: " + " / ".join(f"{st.mean(s):.3f}" for s in slot))
for c, v in total.items():
    if v:
        print(f"  total observations kept, {c}: {st.mean(v):.2f} of 36 (n={len(v)})")
