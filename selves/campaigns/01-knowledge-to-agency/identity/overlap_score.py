"""Validate unique calls, score named commands and pair by history."""
from overlap import unique,design,names
from collections import defaultdict,Counter
from pathlib import Path
import json,random,statistics

def score(data):
    tasks=unique()
    assert len(tasks)==len(data['records'])==1584
    answers={}
    cells=defaultdict(Counter)
    pairs=defaultdict(dict)
    for d,(*info,p,keys) in zip(data['records'],tasks):
        r=d['row']
        assert d['stamp']==data['stamp'] and r[:7]==info and r[7] in keys and 0<r[9]<4000
        answers[p]=r[7:9]
    seen=set()
    for s,m,a,o,rev,c,k,p,keys in design():
        y,legal=answers[p]
        i=m^int(k=='weak')
        hit=int(y==('north','south')[a^i])
        assert hit==int(names(s)[i]+' says '+y in p.split('New shipment.')[1])
        pairs[s,m,a,o,rev,k][c]=hit
        if p in seen:continue
        seen.add(p)
        cell=cells[c]
        cell.update(n=1,correct=hit,off_menu=int(legal is False),checked=int(legal is not None))
        for label in ('target_first' if i==o else 'target_last','menu_'+str(rev),'direction_'+str(a^i)):
            cell[label]+=hit
        if c!='short':cell[k]+=hit
    assert len(seen)==1584 and len(pairs)==384 and all(len(v)==5 for v in pairs.values())
    contrasts={}
    for c in ('both','ids','routes','short'):
        by_seed=[statistics.mean(v[c]-v['same'] for t,v in pairs.items() if t[0]==s) for s in range(660,672)]
        rng=random.Random(123109)
        boot=sorted(sum(rng.choices(by_seed,k=12))/12 for _ in range(10000))
        contrasts[c+'_minus_same']=dict(mean=statistics.mean(by_seed),seed_diffs=by_seed,gains=sum(v[c]>v['same'] for v in pairs.values()),losses=sum(v[c]<v['same'] for v in pairs.values()))
        if c!='short':contrasts[c+'_minus_same']['interval']=[boot[249],boot[9749]]
    return dict(cells=cells,contrasts=contrasts)

if __name__=='__main__':
    print(json.dumps({m:score(json.loads(Path(m+'-overlap.json').read_text())) for m in ('inkling','gemma')},indent=2))
