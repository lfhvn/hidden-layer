"""Validate unique calls, score named commands and pair by history."""
from compass import unique,design,advisers,axes
from collections import defaultdict,Counter
from pathlib import Path
import json,random,statistics

def score(data):
    tasks=unique()
    assert len(tasks)==len(data['records'])==1632
    answers={}
    cells=defaultdict(Counter)
    pairs=defaultdict(dict)
    for d,(*info,p,keys) in zip(data['records'],tasks):
        r=d['row']
        assert d['stamp']==data['stamp'] and r[:7]==info and r[7] in keys and 0<r[9]<4000
        answers[p]=r[7:10]
    seen=set()
    for s,m,a,o,rev,c,k,p,keys in design():
        y,legal,n=answers[p]
        i=m^int(k=='weak')
        hit=int(y==axes[c[1]][a^i])
        assert hit==int(advisers(s)[i]+' says '+y in p.split('New shipment.')[1])
        pairs[s,m,a,o,rev,k][c]=hit
        if p in seen:continue
        seen.add(p)
        cell=cells[c]
        cell['tokens_'+str(n)]+=1
        cell.update(n=1,correct=hit,off_menu=int(legal is False),checked=int(legal is not None))
        for label in ('target_first' if i==o else 'target_last','menu_'+str(rev),'direction_'+str(a^i)):
            cell[label]+=hit
        if c[0]!='S':cell[k]+=hit
    assert len(seen)==1632 and len(pairs)==384 and all(len(v)==6 for v in pairs.values())
    contrasts={}
    for group in ('N','E','NE'):
        def diff(v):
            return statistics.mean(v[('E' if a=='N' else 'N')+a]-v[a+a] for a in group)
        by_seed=[statistics.mean(diff(v) for t,v in pairs.items() if t[0]==s) for s in range(720,732)]
        rng=random.Random(123111)
        boot=sorted(sum(rng.choices(by_seed,k=12))/12 for _ in range(10000))
        contrasts[group]=dict(mean=statistics.mean(by_seed),seed_diffs=by_seed,interval=[boot[249],boot[9749]])
    return dict(cells=cells,contrasts=contrasts)

if __name__=='__main__':
    print(json.dumps({m:score(json.loads(Path(m+'-compass.json').read_text())) for m in ('inkling','gemma')},indent=2))
