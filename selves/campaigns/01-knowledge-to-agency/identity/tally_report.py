"""Recheck paired tallies and aggregate without publishing raw histories."""
from tally import *
from statistics import mean
def analyze(model):
    obj=json.loads((ROOT/(model+'-tally.json')).read_text())
    rows=obj['records']
    assert len(rows)==864 and score(rows)==obj['counts']
    matched=defaultdict(dict)
    for r,task in zip(rows,cases()):
        assert r[:6]==list(task[:6]) and r[6] in range(len(task[-1]))
        s,m,a,o,p,c,y,v,n=r
        if p=='forced':matched[s,m,a,o][c]=(int(y==(a^m)),v is not False)
    out=dict(counts=obj['counts'],max_length=max(r[-1] for r in rows))
    for c,d in [('accurate','raw'),('accurate','reversed'),('raw','reversed')]:
        pairs=[(g[c][0],g[d][0]) for g in matched.values() if g[c][1] and g[d][1]]
        diffs=[sum(g[c][0]-g[d][0] for k,g in matched.items() if k[0]==s)/8 for s in SEEDS2]
        rng=random.Random(1231)
        b=sorted(mean(rng.choices(diffs,k=12)) for _ in range(10000))
        out[c+'_minus_'+d]=dict(seed_differences=diffs,mean=mean(diffs),interval=[b[249],b[9749]],
            paired_legal=[len(pairs),sum(x for x,y in pairs),sum(y for x,y in pairs)],
            gains=sum(g[c][0]>g[d][0] for g in matched.values()),losses=sum(g[c][0]<g[d][0] for g in matched.values()))
    # Factorial contrast holding which ID the summary favors fixed.
    effects=[]
    for seed in SEEDS2:
        effects.append(mean(matched[seed,0,a,o][c][0] + matched[seed,1,a,o][d][0]-1
            for a,o in itertools.product(range(2),repeat=2)
            for c,d in [('accurate','reversed'),('reversed','accurate')]))
    rng=random.Random(1231)
    b=sorted(mean(rng.choices(effects,k=12)) for _ in range(10000))
    out['history_holding_summary_fixed']=dict(seed_differences=effects,mean=mean(effects),interval=[b[249],b[9749]])
    return out
if __name__=='__main__':print(json.dumps({m:analyze(m) for m in MODELS},indent=2))
