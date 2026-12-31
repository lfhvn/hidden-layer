"""Validate the two host outputs and score matched prompt contrasts."""
from reconcile import names,design
from collections import Counter,defaultdict
from pathlib import Path
import json,statistics,random
def score(rows):
    tasks=design()
    assert len(rows)==len(tasks)==576
    d=defaultdict(dict);stats=defaultdict(Counter)
    for r,t in zip(rows,tasks):
        assert r[:7]==list(t[:7]) and r[7] in t[-1] and 0<r[-1]<4000
        seed,m,wrong,pos,rev,kind,last,y,legal,n=r
        hit=int(y==names(seed)[m])
        d[seed,m,rev,wrong,pos][kind]=(hit,legal is not False)
        k=('false' if wrong else 'true')+'_'+pos+'_'+kind
        stats[k].update(n=1,right=hit,off_menu=int(legal is False),first_option=int(y==t[-1][0]),last_tied_or_wrong=int(last<=2),right_on_these=hit*int(last<=2))
        stats[k]['right_order_'+str(rev)]+=hit
    assert len(d)==192 and all(len(v)==3 for v in d.values())
    contrasts={}
    for wrong in (0,1):
        for pos in ('first','last'):
            vals=[r for k,r in d.items() if k[-2:]==(wrong,pos)]
            legal=[r for r in vals if r['add'][1] and r['warning'][1]]
            diffs=[statistics.mean(r['add'][0]-r['warning'][0] for k,r in d.items() if k[0]==s and k[-2:]==(wrong,pos)) for s in range(420,432)]
            rng=random.Random(123103)
            boot=sorted(statistics.mean(rng.choices(diffs,k=12)) for _ in range(10000))
            contrasts[('false' if wrong else 'true')+'_'+pos]=dict(add_minus_warning=statistics.mean(diffs),interval=[boot[249],boot[9749]],seed_diffs=diffs,
                gains=sum(v['add'][0]>v['warning'][0] for v in vals),losses=sum(v['add'][0]<v['warning'][0] for v in vals),
                legal_n=len(legal),legal_add=sum(v['add'][0] for v in legal),legal_warning=sum(v['warning'][0] for v in legal))
    return dict(counts=stats,contrasts=contrasts)
if __name__=='__main__':print(json.dumps({m:score(json.loads(Path(m+'-reconcile.json').read_text())['records']) for m in ('inkling','gemma')},indent=2))
