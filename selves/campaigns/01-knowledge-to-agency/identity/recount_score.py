"""Join by seed, mirror, current report and speaker order. Publish aggregate counts only."""
from recount import design,recall,names
import json,random,statistics
from collections import Counter,defaultdict
from pathlib import Path

def compare(model):
    d=defaultdict(dict)
    baseline=json.loads(Path('../recall',model+'-recall.json').read_text())['records']
    assert len(baseline)==1728
    for rec,t in zip(baseline,recall.design()):
        assert rec[:7]==list(t[:7])
        s,m,a,o,c,pos,q,y,v,n=rec
        if q=='events' and pos==16:
            d[s,m,a,o][c]=int(y==names(s)[m])
    rows=json.loads(Path(model+'-recount.json').read_text())['records']
    assert len(rows)==396
    off=Counter()
    for r,t in zip(rows,design()):
        assert r[:6]==list(t[:6]) and r[6] in t[-1] and 0<r[8]<4000
        s,m,a,o,arm,hits,y,v,n=r
        x=d[s,m,a,o]
        x[arm]=int(y==names(s)[m])
        x['hits']=hits
        off[arm]+=int(v is False)
    assert len(d)==96 and sum('replay' in x for x in d.values())==12
    out=dict(replay_mismatch=sum(x['replay']!=x['reversed'] for x in d.values() if 'replay' in x),off_menu=off)
    arms=['accurate','reversed','raw','neutral','blocks','conflict']
    for name,which in [('all',lambda h:True),('last_tied_or_wrong',lambda h:h<=2),('last_stronger',lambda h:h>2)]:
        xs=[v for v in d.values() if which(v['hits'])]
        out[name]=dict(n=len(xs),**{arm:sum(x[arm] for x in xs) for arm in arms})
    for a,b in [('raw','reversed'),('blocks','conflict'),('blocks','raw'),('conflict','reversed'),('neutral','raw')]:
        vals=[statistics.mean(x[a]-x[b] for k,x in d.items() if k[0]==s) for s in range(360,372)]
        rng=random.Random(123102)
        boot=sorted(statistics.mean(rng.choices(vals,k=12)) for _ in range(10000))
        out[a+'_minus_'+b]=dict(mean=statistics.mean(vals),interval=[boot[249],boot[9749]],seed_diffs=vals,
            gains=sum(x[a]>x[b] for x in d.values()),losses=sum(x[a]<x[b] for x in d.values()))
    return out
if __name__=='__main__':print(json.dumps({m:compare(m) for m in ('inkling','gemma')},indent=2))
