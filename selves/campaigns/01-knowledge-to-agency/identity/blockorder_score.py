"""Compare matched batch orders, resampling entire seeds."""
from blockorder import design
from collections import defaultdict
from pathlib import Path
import json, random

def score(rows):
    tasks = design()
    assert len(rows) == len(tasks) == 960
    cells = defaultdict(lambda: defaultdict(dict))
    for r,t in zip(rows,tasks):
        seed,m,late,cond,rev,warn,correct,y,legal,n = r
        assert r[:7] == list(t[:7]) and y in t[-1] and 0 < n < 4000
        cells[cond + ('_warning' if warn else '_direct')][seed,m,rev][late] = int(correct == y)
    out = {}
    for name, pairs in sorted(cells.items()):
        assert len(pairs) == 48 and all(len(p)==2 for p in pairs.values())
        diffs = [sum(p[0]-p[1] for k,p in pairs.items() if k[0]==s)/4 for s in range(480,492)]
        rng = random.Random(123104)
        boot = sorted(sum(rng.choices(diffs,k=12))/12 for _ in range(10000))
        out[name] = dict(second=sum(p[0] for p in pairs.values()),last=sum(p[1] for p in pairs.values()),
                         losses=sum(p[0]>p[1] for p in pairs.values()),gains=sum(p[0]<p[1] for p in pairs.values()),
                         seed_diffs=diffs,interval=[boot[249],boot[9749]])
    return dict(unrestricted_checked=sum(r[8] is not None for r in rows),
                off_menu=sum(r[8] is False for r in rows),cells=out)

if __name__ == '__main__':
    print(json.dumps({m:score(json.loads(Path(m+'-blockorder.json').read_text())['records'])
                      for m in ('inkling','gemma')},indent=2))
