"""Recompute matched placement, summary and history contrasts at seed level."""
from placement import design
from pathlib import Path
import json,random,statistics
from collections import defaultdict
def describe(xs):
    rng=random.Random(123100)
    means=sorted(statistics.mean(rng.choices(xs,k=len(xs))) for _ in range(10000))
    return dict(mean=statistics.mean(xs),interval=[means[249],means[9749]],seeds=xs)
def score(rows):
    tasks=design()
    assert len(rows)==len(tasks)==384
    data=defaultdict(dict)
    for r,t in zip(rows,tasks):
        assert r[:6]==list(t[:6]) and r[6] in (0,1) and r[8]<4000
        s,m,a,o,c,pos,y,v,n=r
        data[s,m,a,o][pos,c]=int(y==(a^m)),v is not False
    assert len(data)==96 and all(len(v)==4 for v in data.values())
    out={};effects={}
    for pos in ('first','last'):
        pairs=[(g[pos,'accurate'],g[pos,'reversed']) for g in data.values()]
        legal=[(a,b) for (a,x),(b,y) in pairs if x and y]
        effects[pos]=[statistics.mean(g[pos,'accurate'][0]-g[pos,'reversed'][0] for k,g in data.items() if k[0]==s) for s in range(300,312)]
        hist=[statistics.mean(g[pos,'accurate'][0]+g[pos,'reversed'][0]-1 for k,g in data.items() if k[0]==s) for s in range(300,312)]
        out[pos]=dict(accurate=sum(a for (a,x),_ in pairs),reversed=sum(b for _,(b,y) in pairs),
            legal_pairs=[len(legal),sum(a for a,b in legal),sum(b for a,b in legal)],
            gains=sum(a>b for (a,x),(b,y) in pairs),losses=sum(a<b for (a,x),(b,y) in pairs),
            summary=describe(effects[pos]),history=describe(hist))
    out['last_minus_first']=describe([a-b for a,b in zip(effects['last'],effects['first'])])
    return out
if __name__=='__main__':
    print(json.dumps({m:score(json.loads(Path(m+'-placement.json').read_text())['records']) for m in ('inkling','gemma')},indent=2))
