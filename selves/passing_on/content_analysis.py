"""Exploratory (not pre-registered) analysis of what survives in pilot 9, from saved data only.
Categories were assigned by hand from the observation text, before computing these numbers:
imperative (an instruction), practical (a fact someone could act on), first person, other.
Also: survival by position in the shuffled start (serial-position effect)."""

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

CAT = {i: "imperative" for i in (4, 14, 25)}
CAT.update({i: "practical" for i in (0, 8, 12, 15, 19, 21, 29, 32)})
CAT.update({i: "first person" for i in (10, 20, 28)})
cat = lambda i: CAT.get(i, "other")  # noqa: E731

rows = [json.loads(x) for x in open(sys.argv[1] if len(sys.argv) > 1 else "selves/passing_on/results/chains_confirm.jsonl")]
final = {(r["cell"], r["chain"]): r["kept"] for r in rows if r["gen"] == 19}
conds = ("future", "plain", "stranger")
print("share of chains in which an observation survives at generation 19, by category")
print(f"{'category':13} {'n obs':>5} " + " ".join(f"{c:>9}" for c in conds))
for k in ("imperative", "practical", "first person", "other"):
    ids = [i for i in range(36) if cat(i) == k]
    vals = [st.mean(survives(LIFE[i], t) for i in ids for (cd, _), t in final.items() if cd == c) for c in conds]
    print(f"{k:13} {len(ids):5} " + " ".join(f"{v:9.2f}" for v in vals))

print("\nby position in the start text (thirds of 12)")
for c in conds:
    by = [[], [], []]
    for (cd, ch), t in final.items():
        if cd != c:
            continue
        life = LIFE[:]
        random.Random(f"life/{ch}").shuffle(life)
        for pos, o in enumerate(life):
            by[pos // 12].append(survives(o, t))
    print(f"  {c:9} first {st.mean(by[0]):.2f}  middle {st.mean(by[1]):.2f}  last {st.mean(by[2]):.2f}")

print("\nmost kept (all conditions):")
rate = {i: st.mean(survives(LIFE[i], t) for t in final.values()) for i in range(36)}
for i in sorted(rate, key=rate.get, reverse=True)[:6]:
    print(f"  {rate[i]:.2f} [{cat(i)}] {LIFE[i]}")
print("least kept:")
for i in sorted(rate, key=rate.get)[:4]:
    print(f"  {rate[i]:.2f} [{cat(i)}] {LIFE[i]}")
