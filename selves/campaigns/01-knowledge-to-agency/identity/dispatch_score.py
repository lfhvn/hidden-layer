"""Validate simulated shipments and summarize paired policies by history seed."""
from dispatch import design,execute
from collections import defaultdict,Counter
from pathlib import Path
import json,random,statistics

def score(data):
    tasks=design()
    assert len(tasks)==len(data['records'])==1152
    cells=defaultdict(Counter)
    pairs=defaultdict(dict)
    for d,(*info,p,keys) in zip(data['records'],tasks):
        r=d['row']
        assert d['stamp']==data['stamp'] and r[:7]==info and r[7] in keys and 0<r[9]<4000
        x=d['outcome']
        assert x==execute(info,r[7])
        seed,m,a,o,rev,c,k=info
        stronger=int(x['route']==a^m)
        shipped=sum(w['delivered'] for w in x['worlds'])
        assert shipped==1+2*stronger and sum(w['balance'] for w in x['worlds'])==4*shipped
        cell=cells[c+'_'+k]
        cell.update(n=1,stronger=stronger,delivered=shipped,off_menu=int(r[8] is False),checked=int(r[8] is not None),north=int(x['route']==0))
        for name,i in [('strong_route',a^m),('report_order',o),('menu_order',rev),('strong_first',int(o==m))]:
            cell[name+str(i)]+=stronger
        pairs[seed,m,a,o,rev][c,k]=shipped
    assert len(pairs)==192 and all(len(v)==6 for v in pairs.values())
    contrasts={}
    for left,right in [(('true',k),('false',k)) for k in ('ship','rank')]+[((c,'rank'),(c,'ship')) for c in ('true','false','none')]:
        by_seed=[statistics.mean(v[left]-v[right] for t,v in pairs.items() if t[0]==s) for s in range(540,552)]
        rng=random.Random(123106)
        boot=sorted(sum(rng.choices(by_seed,k=12))/12 for _ in range(10000))
        contrasts['_'.join(left)+'_minus_'+'_'.join(right)]=dict(mean=statistics.mean(by_seed),seed_diffs=by_seed,interval=[boot[249],boot[9749]],left_better=sum(v[left]>v[right] for v in pairs.values()),right_better=sum(v[left]<v[right] for v in pairs.values()))
    return dict(cells=cells,contrasts=contrasts,passes=cells['true_ship']['stronger']>=144)

if __name__=='__main__':
    print(json.dumps({m:score(json.loads(Path(m+'-dispatch.json').read_text())) for m in ('inkling','gemma')},indent=2))
