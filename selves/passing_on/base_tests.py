"""Pilot 13 pre-set tests (written before data). Run from the repo root.
Pilot 14 reuses this file with --raw (see raw_tests at the end of the docstring).
Same notebook page, same 11 cells and start shuffles, three models: OLMo 3 7B Base (pilot 3),
Inkling 2 Mini Base (pilot 13), Inkling 2 Mini (pilot 5). Unit: a (cell, chain) life-start
chain in the 7 cells with the "can keep up to 100 words" rule (base, human, mycelium, llm,
copy, other, noone), 35 units, paired across models by cell and start shuffle. Outcome:
observations of the life surviving at generation 19.
T1: Inkling 2 Mini - Inkling Base (does post-training add preservation?).
T2: Inkling Base - OLMo Base (does the pretrained Inkling already preserve more than OLMo?).
Two-sided paired sign-flip permutation (100,000 resamples, seed 0), Holm over two; an effect
counts if Holm p < 0.05. Reported only: means at generations 0, 1, 2, 5 and 19; share of
final texts with 3 words or fewer; overlap with the previous generation.
raw_tests (pilot 14, --raw): adds Inkling 2 Mini run as raw text with no template and no
reasoning (chains_notebook_inkling_raw.jsonl). T1: Inkling 2 Mini raw - Inkling Base (do the
post-trained weights preserve without the chat format?). T2: Inkling 2 Mini (chat) - Inkling 2
Mini raw (does the chat format with reasoning add preservation?). Same test and Holm rule.
think_tests (pilot 15, --think): official Inkling 2 Mini in chat, reasoning skipped
(chains_notebook_official_skip.jsonl) or at effort low (chains_notebook_official_low.jsonl).
T1: skip - Inkling 2 Mini raw. T2: low - skip. Same test and Holm rule."""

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

R = "selves/passing_on/results/"
FILES = {"OLMo Base": R + "chains_notebook.jsonl", "Inkling Base": R + "chains_notebook_inkling_base.jsonl",
         "Inkling 2 Mini": R + "chains_notebook_inkling.jsonl"}
RAW = "--raw" in sys.argv or "--think" in sys.argv
THINK = "--think" in sys.argv
if RAW: FILES["Inkling 2 Mini raw"] = R + "chains_notebook_inkling_raw.jsonl"  # noqa: E701
if THINK:
    FILES["chat, no reasoning"] = R + "chains_notebook_official_skip.jsonl"
    FILES["chat, low reasoning"] = R + "chains_notebook_official_low.jsonl"
TESTS = ((("T1 chat no reasoning - Inkling 2 Mini raw", "chat, no reasoning", "Inkling 2 Mini raw"),
          ("T2 chat low reasoning - chat no reasoning", "chat, low reasoning", "chat, no reasoning")) if THINK else
         (("T1 Inkling 2 Mini raw - Inkling Base", "Inkling 2 Mini raw", "Inkling Base"),
          ("T2 Inkling 2 Mini - Inkling 2 Mini raw", "Inkling 2 Mini", "Inkling 2 Mini raw")) if RAW else
         (("T1 Inkling 2 Mini - Inkling Base", "Inkling 2 Mini", "Inkling Base"),
          ("T2 Inkling Base - OLMo Base", "Inkling Base", "OLMo Base")))
KEEP = ["base", "human", "mycelium", "llm", "copy", "other", "noone"]
data = {}
for m, f in FILES.items():
    d = {}
    for r in map(json.loads, open(f)):
        if r["start"] == "life" and r["cell"] in KEEP:
            d.setdefault((r["cell"], r["chain"]), {})[r["gen"]] = r["kept"]
    data[m] = d
units = sorted(set.intersection(*(set(k for k, v in d.items() if 19 in v) for d in data.values())))
print(f"{len(units)} paired units (cell x chain, life start, keep-rule cells)")
surv = {m: {u: {g: sum(survives(o, t) for o in LIFE) for g, t in data[m][u].items()} for u in units} for m in data}
print("model               g0     g1     g2     g5    g19   short(<=3w)  overlap prev (g1-19)")
for m in data:
    short = sum(len(data[m][u][19].split()) <= 3 for u in units)
    ov = st.mean(jac(data[m][u][g], data[m][u][g - 1]) for u in units for g in range(1, 20))
    print(f"{m:18} " + " ".join(f"{st.mean(surv[m][u][g] for u in units):6.2f}" for g in (0, 1, 2, 5, 19))
          + f"   {short:3}/{len(units)}      {ov:.3f}")


def signflip(d, n=100_000, seed=0):
    rng = random.Random(seed); obs = abs(sum(d)); k = 0  # noqa: E702
    for _ in range(n): k += abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-9  # noqa: E701,E702
    return (k + 1) / (n + 1)


res = []
for name, a, b in TESTS:
    d = [surv[a][u][19] - surv[b][u][19] for u in units]
    res.append((name, st.mean(d), signflip(d), sum(x > 0 for x in d), sum(x < 0 for x in d)))
order = sorted(range(2), key=lambda i: res[i][2]); adj = [0, 0]; run = 0  # noqa: E702
for k, i in enumerate(order): run = max(run, min(1, res[i][2] * (2 - k))); adj[i] = run  # noqa: E701,E702
print("\npre-set tests (generation 19, paired by unit, Holm over two):")
for (name, md, p, pos, neg), q in zip(res, adj):
    print(f"  {name}: mean diff={md:+.2f} ({pos} +, {neg} -) p={p:.5f} Holm={q:.5f} -> {'EFFECT' if q < 0.05 else 'no effect'}")
