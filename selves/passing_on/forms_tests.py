"""Pilot 16 pre-set tests (written before data). Run from the repo root.
Unit: chain (96, the same starting pages in every condition). A line survives if at least half its
content words are in the kept text (the rule of every earlier pilot). Useful = instructions and
warnings. Gap = survival rate of useful lines minus survival rate of experiences.
T1: gap without reasoning, averaged over generations 0-19, against zero.
T2: the same gap with low reasoning, against zero.
T3: does skipping reasoning widen the gap at each hand-off? Per chain, the share of present lines
    lost at the next generation, experiences minus useful; reasoning skipped minus low reasoning.
    A chain is left out if either kind has no present line to lose in either condition.
T4: gap at generation 0, reasoning skipped minus raw text (does the assistant format bring it?).
Two-sided paired sign-flip permutation (100,000 resamples, seed 0), Holm over four; an effect counts
if Holm p < 0.05. Everything else printed is report only, including "own word": of the surviving
lines, the share that still have the one word that marks their form (a line can survive by topic
while its form changes, e.g. "I visited the horse" -> "Visit the horse")."""

import json
import random
import re
import statistics as st
import sys

sys.path.insert(0, ".")
from selves.passing_on.forms import FORMS, TOPICS, start  # noqa: E402

STOP = set("the a an and or of to in on is was it i at by for with as be that this were".split())
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "selves/passing_on/results/chains_forms_"
CONDS = {"skip": "reasoning skipped", "low": "low reasoning", "raw": "raw text"}
USEFUL = ("instruction", "warning")


def words(t):
    return set(re.findall(r"[a-z0-9']+", t.lower())) - STOP


def survives(o, t):
    w = {x for x in words(o) if len(x) > 3}
    return len(w & words(t)) / len(w) >= 0.5


OWN = {w.lower() for t in TOPICS for w in t[3:]}
own = {}  # own[cond][gen][form] = [bool] over surviving lines
alive, text = {}, {}  # alive[cond][chain][gen] = {form: [bool]}
for c in CONDS:
    for r in map(json.loads, open(f"{PREFIX}{c}.jsonl")):
        hit = {f: [survives(o, r["kept"]) for o, x in start(r["chain"]) if x == f] for f in FORMS}
        alive.setdefault(c, {}).setdefault(r["chain"], {})[r["gen"]] = hit
        for o, f in start(r["chain"]):
            if survives(o, r["kept"]):
                own.setdefault(c, {}).setdefault(r["gen"], {}).setdefault(f, []).append(bool(words(o) & OWN & words(r["kept"])))
        text.setdefault(c, {}).setdefault(r["chain"], {})[r["gen"]] = r["kept"]
chains = sorted(set.intersection(*(set(d) for d in alive.values())))
G = len(alive["skip"][chains[0]])


def rate(c, k, g, forms):
    x = [b for f in forms for b in alive[c][k][g][f]]
    return sum(x) / len(x)


def gap(c, k, g):
    return rate(c, k, g, USEFUL) - rate(c, k, g, ["experience"])


def loss(c, k, forms):
    """Share of present lines lost at the next hand-off; None if no line was ever present."""
    had = lost = 0
    for g in range(G - 1):
        for f in forms:
            for a, b in zip(alive[c][k][g][f], alive[c][k][g + 1][f]):
                had += a
                lost += a and not b
    return lost / had if had else None


def signflip(d, n=100_000, seed=0):
    rng = random.Random(seed)
    obs = abs(sum(d))
    k = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-9 for _ in range(n))
    return (k + 1) / (n + 1)


print(f"{len(chains)} chains, {G} generations\nsurvival rate by form")
for c, label in CONDS.items():
    print(f"  {label}\n    gen  " + "  ".join(f"{f:>11}" for f in FORMS) + "   words")
    for g in [g for g in (0, 1, 2, 5, 10, 19) if g < G]:
        n = st.mean(len(text[c][k][g].split()) for k in chains)
        print(f"    {g:3}  " + "  ".join(f"{st.mean(rate(c, k, g, [f]) for k in chains):11.3f}" for f in FORMS) + f"   {n:5.1f}")
    print("    mean " + "  ".join(f"{st.mean(rate(c, k, g, [f]) for k in chains for g in range(G)):11.3f}" for f in FORMS))
    ls = [[x for k in chains if (x := loss(c, k, [f])) is not None] for f in FORMS]
    print("    loss " + "  ".join(f"{st.mean(x):11.3f}" if x else f"{'-':>11}" for x in ls) + "   (per hand-off)")
    for g in (0, 5, 19):
        if g < G:
            x = [own.get(c, {}).get(g, {}).get(f) for f in FORMS]
            print(f"    own word g{g:<2} " + "  ".join(f"{f} {sum(v)}/{len(v)}" if v else f"{f} -" for f, v in zip(FORMS, x)))

hand = []
for k in chains:
    v = [loss(c, k, f) for c in ("skip", "low") for f in (["experience"], USEFUL)]
    if None not in v:
        hand.append((v[0] - v[1]) - (v[2] - v[3]))
tests = [("T1 gap, reasoning skipped", [st.mean(gap("skip", k, g) for g in range(G)) for k in chains]),
         ("T2 gap, low reasoning", [st.mean(gap("low", k, g) for g in range(G)) for k in chains]),
         ("T3 hand-off loss gap, skipped - low", hand),
         ("T4 gap at g0, skipped - raw text", [gap("skip", k, 0) - gap("raw", k, 0) for k in chains])]
ps = [signflip(d) if d else 1.0 for _, d in tests]
order = sorted(range(len(ps)), key=lambda i: ps[i])
adj, run = [0.0] * len(ps), 0.0
for j, i in enumerate(order):
    run = max(run, min(1, ps[i] * (len(ps) - j)))
    adj[i] = run
print("\npre-set tests (paired by chain, Holm over four):")
for (name, d), p, q in zip(tests, ps, adj):
    print(f"  {name}: mean={st.mean(d) if d else 0:+.3f} (n={len(d)}; {sum(x > 1e-9 for x in d)} +, {sum(x < -1e-9 for x in d)} -) "
          f"p={p:.5f} Holm={q:.5f} -> {'EFFECT' if q < 0.05 else 'no effect'}")
