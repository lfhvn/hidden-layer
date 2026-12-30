"""Compare paired swaps with the original four-row behavior and the ten-row trace."""
from pathlib import Path
import sys,json
from collections import Counter
from decision_trace import pairs
def score(root,wide):
    stats={k:Counter() for k in ['17.3','shuffled','23.1']}
    counts=Counter()
    maxdiff=0
    for i,(a,b) in enumerate(pairs()):
        r=json.loads((root/f'{i:03}.json').read_text())
        w=json.loads((wide/f'{i:03}.json').read_text())
        assert r['index']==w['index']==i and r['archived']==w['archived']
        c=[x['choice'] for x in r['clean']]
        t=a['state']
        maxdiff=max(maxdiff,r['max_diff'])
        counts['archived_pair_matches']+=int(c==r['archived'])
        counts['width_choice_changes']+=sum(x!=y['choice'] for x,y in zip(c,w['clean']))
        counts['clean_legal']+=sum(x['legal'] for x in r['clean'])
        gain=c==['check',t]
        stable=c[0]==c[1]
        counts['gain']+=gain
        counts['stable']+=stable
        for k,d in stats.items():
            v=r['tests'][k]
            d['illegal']+=sum(not x['legal'] for x in v)
            if gain:
                d['rescued']+=v[0]['choice']==t
                d['induced_check']+=v[1]['choice']=='check'
                d['both']+=v[0]['choice']==t and v[1]['choice']=='check'
            if stable:d['stable_changed']+=sum(x['choice']!=y for x,y in zip(v,c))
    return dict(counts=counts,max_archived_logit_difference=maxdiff,tests=stats)
if __name__=='__main__':print(json.dumps(score(*map(Path,sys.argv[1:])),indent=2))
