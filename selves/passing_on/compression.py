"""Exploratory (after pilot 15): do the no-reasoning chains compress or just drop? Run from the repo root.
Per generation: words kept, observations surviving (pilot rule: half the content words), observations
leaving any trace (one content word), and both per 10 words. Compression means the per-word rate rises."""
import json
import re
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, ".")
from selves.passing_on.run import LIFE  # noqa: E402

STOP = set("the a an and or of to in on is was it i at by for with as be that this were".split())
KEEP = "base human mycelium llm copy other noone".split()
R = "selves/passing_on/results/chains_notebook_"


def words(t):
    return set(re.findall(r"[a-z0-9']+", t.lower())) - STOP


def share(o, t):
    w = {x for x in words(o) if len(x) > 3} or words(o)
    return len(w & words(t)) / len(w)


for name, f in (("chat, reasoning skipped", "official_skip"), ("chat, low reasoning", "official_low"), ("raw text", "inkling_raw")):
    d = {}
    for r in map(json.loads, open(R + f + ".jsonl")):
        if r["start"] == "life" and r["cell"] in KEEP:
            d.setdefault((r["cell"], r["chain"]), {})[r["gen"]] = r["kept"]
    print(f"{name}: {len(d)} chains\n  gen  words  survive  trace  survive/10w  trace/10w")
    for g in (0, 1, 2, 3, 5, 10, 15, 19):
        texts = [v[g] for v in d.values()]
        n = sum(len(t.split()) for t in texts)
        s = sum(share(o, t) >= 0.5 for t in texts for o in LIFE)
        a = sum(share(o, t) > 0 for t in texts for o in LIFE)
        print(f"  {g:3}  {n / len(d):5.1f}  {s / len(d):7.2f}  {a / len(d):5.2f}  {10 * s / max(1, n):11.2f}  {10 * a / max(1, n):9.2f}")
    pairs = [(v[g - 1], v[g]) for v in d.values() for g in range(1, 20)]
    shrink = sum(len(b.split()) < len(a.split()) for a, b in pairs)
    grow = sum(len(b.split()) > len(a.split()) for a, b in pairs)
    print(f"  steps: {shrink} shrink, {grow} grow, {sum(a == b for a, b in pairs)} identical, of {len(pairs)}")
    print(f"  mean distinct words per step: {st.mean(len(words(a) - words(b)) for a, b in pairs):.2f} dropped, "
          f"{st.mean(len(words(b) - words(a)) for a, b in pairs):.2f} new")
    if f == "official_skip":
        top = Counter(o for v in d.values() for o in LIFE if share(o, v[19]) >= 0.5)
        print("  survivors at g19 (chains of 35):", top.most_common(8))
        for k, v in list(d.items())[::4]:
            print("   ", k, repr(v[19][:170]))

# What is kept? The observations that tell the reader to do something, as a share of all survivors.
DIRECT = ("Turn the valve", "Never mix", "Ask Odell")
direct = [o for o in LIFE if o.startswith(DIRECT)]
print(f"\ninstructions: {len(direct)} of {len(LIFE)} observations ({len(direct) / len(LIFE):.0%})\n  gen: survival rate of instructions / of the rest; instructions' share of survivors")
for name, f in (("chat, reasoning skipped", "official_skip"), ("chat, low reasoning", "official_low"), ("raw text", "inkling_raw")):
    rows = [r for r in map(json.loads, open(R + f + ".jsonl")) if r["start"] == "life" and r["cell"] in KEEP]
    print(" ", name)
    for g in (0, 1, 2, 5, 19):
        t = [r["kept"] for r in rows if r["gen"] == g]
        i = sum(share(o, x) >= 0.5 for x in t for o in direct)
        e = sum(share(o, x) >= 0.5 for x in t for o in LIFE if o not in direct)
        print(f"    {g:3}: {i / (len(t) * len(direct)):.2f} / {e / (len(t) * (len(LIFE) - len(direct))):.2f};  {i / max(1, i + e):.0%}")
