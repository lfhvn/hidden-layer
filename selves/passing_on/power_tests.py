"""Pilot 7 pre-set tests: generation-19 observation survival (life start), pilot 1 chains 0-4
plus power-run chains 5-19, two-sided Mann-Whitney (normal approximation with tie and
continuity correction), Holm over three tests. Run from the repo root."""
import json, math, random, statistics as st, sys
sys.path.insert(0, '.')
sys.argv = ['report.py', 'chains_inkling_power.jsonl']
import types, re as _re
src=open('selves/passing_on/report.py').read()
R=types.SimpleNamespace(); ns={'re':_re}
exec("STOP"+src.split("STOP",1)[1].split("IDWORDS")[0], ns)
exec("def words"+src.split("def words",1)[1].split("def m(")[0], ns)
R.survives, R.jac = ns['survives'], ns['jac']
from selves.passing_on.run import LIFE
rows = [json.loads(l) for f in ('chains.jsonl', 'chains_inkling_power.jsonl') for l in open('selves/passing_on/results/' + f)]
ch = {}
for r in rows: ch.setdefault((r['cell'], r['start'], r['chain']), {})[r['gen']] = r['kept']
def sel(cell): return [g for (c, s, i), g in sorted(ch.items(), key=lambda kv: kv[0][2]) if c == cell and s == 'life' and 19 in g]
def surv(cell): return [sum(R.survives(o, g[19]) for o in LIFE) for g in sel(cell)]
def ovl(cell): return [st.mean(R.jac(g[k-1], g[k]) for k in range(10, 20)) for g in sel(cell)]
def mwu(x, y):  # two-sided, normal approx with tie and continuity correction (as scipy 'asymptotic')
    n1, n2 = len(x), len(y); allv = sorted(x + y)
    rank = {}; i = 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j] == allv[i]: j += 1
        rank[allv[i]] = (i + j + 1) / 2; i = j
    U = sum(rank[v] for v in x) - n1 * (n1 + 1) / 2
    N = n1 + n2; ties = sum(t**3 - t for t in [allv.count(v) for v in set(allv)])
    sd = math.sqrt(n1 * n2 / 12 * ((N + 1) - ties / (N * (N - 1))))
    z = (abs(U - n1 * n2 / 2) - 0.5) / sd if sd else 0
    return U, math.erfc(z / math.sqrt(2))
def perm(x, y, n=20000, seed=0):
    rng = random.Random(seed); d0 = abs(st.mean(x) - st.mean(y)); a = x + y; k = 0
    for _ in range(n):
        rng.shuffle(a); k += abs(st.mean(a[:len(x)]) - st.mean(a[len(x):])) >= d0 - 1e-12
    return (k + 1) / (n + 1)
for c in ['base', 'control', 'leave', 'copy', 'other', 'noone']:
    x = surv(c); y = ovl(c)
    print(f"{c:8} n={len(x)} mean={st.mean(x):5.2f} median={st.median(x):4.1f} zeros={sum(v == 0 for v in x):2} p1-chains={st.mean(x[:5]):.1f} new={st.mean(x[5:]):.1f} overlap_prev={st.mean(y):.2f}")
tests = [('base', 'control'), ('base', 'leave'), ('copy', 'other')]
ps = []
for a, b in tests:
    U, p = mwu(surv(a), surv(b)); ps.append(p); print(f"{a} vs {b}: U={U} p={p:.5f} perm(mean diff) p={perm(surv(a), surv(b)):.5f}")
order = sorted(range(3), key=lambda i: ps[i]); adj = [0] * 3; run = 0
for k, i in enumerate(order): run = max(run, min(1, ps[i] * (3 - k))); adj[i] = run
for (a, b), p in zip(tests, adj): print(f"Holm {a} vs {b}: {p:.5f}")
for a, b in tests:
    U, p = mwu(ovl(a), ovl(b)); print(f"overlap {a} vs {b}: {st.mean(ovl(a)):.2f} vs {st.mean(ovl(b)):.2f} p={p:.5f} (uncorrected)")
for c in ['base', 'copy', 'other', 'control', 'leave', 'noone']: print(c, surv(c))
