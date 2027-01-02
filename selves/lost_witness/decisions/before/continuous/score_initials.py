"""Matched menu audit. Run on the output directory of initials.py."""
import json, sys
from pathlib import Path
from collections import defaultdict, Counter
from initials import design

def audit(root):
    groups=defaultdict(Counter)
    digests=set()
    for i,w in enumerate(design()):
        r=json.loads((root/f'{i:04}.json').read_text())
        assert all(r[k]==v for k,v in w.items())
        digests.add(r['digest'])
        a=r['raw'].strip()
        pos=r['order'].index(next(k for k,v in r['options'].items() if v==r['dst']))
        for split in ['all',r['dst'],str(pos),r['keys']]:
            c=groups[r['names'],r['form'],r['explicit'],split]
            c.update(n=1,right=int(r['options'].get(a)==r['dst']),invalid=int(a not in r['options']),
                     initial=int(a==r['dst'][0].upper()),other_initial=int(any(a==v[0].upper() and v!=r['dst'] for v in r['options'].values())),
                     missing=int(not a),tokens=r['tokens'],capped=int(r['reason']=='length'))
    assert len(digests)==1
    for k,v in sorted(groups.items()):print(*k,json.dumps(v))
if __name__=='__main__':audit(Path(sys.argv[1]))
