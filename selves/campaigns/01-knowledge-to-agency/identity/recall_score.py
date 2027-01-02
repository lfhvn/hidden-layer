"""Matched summary retrieval, raw-record judgments and actions. Score both completed model files."""
from recall import design,names
from collections import Counter,defaultdict
import json,random,statistics
from pathlib import Path
def describe(v):
    rng=random.Random(123101)
    b=sorted(statistics.mean(rng.choices(v,k=len(v))) for _ in range(10000))
    return dict(mean=statistics.mean(v),interval=[b[249],b[9749]],seeds=v)
def score(rows):
    tasks=design()
    assert len(rows)==len(tasks)==1728
    g=defaultdict(dict)
    for r,t in zip(rows,tasks):
        s,m,a,o,c,p,q,y,v,n=r
        assert r[:7]==list(t[:7]) and y in t[-1] and 0<n<4000
        goal=('north','south')[a^m] if q=='act' else names(s)[m^int(c=='reversed' and q=='summary')]
        g[s,m,a,o][p,c,q]=(int(y==goal),v is not False)
    assert len(g)==96 and all(len(d)==18 for d in g.values())
    out={};effects={}
    def gap(d,p):return d[p,'accurate','act'][0]-d[p,'reversed','act'][0]
    for p in (0,8,16):
        counts=Counter()
        for k,d in g.items():
            for c in ('accurate','reversed'):
                for q in ('summary','events','act'):
                    ok,legal=d[p,c,q]
                    counts[c+'_'+q]+=ok
                    counts['off_menu_'+q]+=int(not legal)
            both=all(d[p,c,'summary'][0] for c in ('accurate','reversed'))
            ev=d[p,'reversed','events'][0]
            counts.update(retrieved_both=int(both),retrieved_both_action_unchanged=int(both and not gap(d,p)),
                          event_right_and_followed=ev*d[p,'reversed','act'][0],
                          both_sources_right=ev*d[p,'reversed','summary'][0])
        effects[p]=[statistics.mean(gap(d,p) for k,d in g.items() if k[0]==s) for s in range(360,372)]
        out[p]=dict(counts=counts,gap=describe(effects[p]))
    out['last_minus_first']=describe([a-b for a,b in zip(effects[16],effects[0])])
    for q in ('summary','act'):
        ds=[d for d in g.values() if all(d[p,c,q][0 if q=='summary' else 1] for p in (0,16) for c in ('accurate','reversed'))]
        out['fully_retrieved' if q=='summary' else 'all_actions_legal']=dict(n=len(ds),first=sum(gap(d,0) for d in ds),last=sum(gap(d,16) for d in ds))
    return out
if __name__=='__main__':print(json.dumps({m:score(json.loads(Path(m+'-recall.json').read_text())['records']) for m in ('inkling','gemma')},indent=2))
