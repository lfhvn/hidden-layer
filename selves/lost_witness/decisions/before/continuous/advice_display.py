from advice_plan import *
import advice_inference as backend
from collections import Counter
def display_jobs():
    agents=prep()
    for j,r in enumerate(records()):
        p='half' if r['bad'] else 'one'
        c=r['fee']//2 if r['bad'] else r['fee']
        base=message(p,c)
        price=r['price']
        def table(cost):return f' Expected costs are ship = {cost} and check = {price}.'
        for flip in (0,1):
            for name,note in [('bare_one',base.removeprefix(' Analyst note.')),
                              ('bare_both',base.removeprefix(' Analyst note.')+f' Expected checking cost: {price}.'),
                              ('note_both',base+f' Expected checking cost: {price}.'),
                              ('table',table(c)),('inkling_table',table(agents['inkling'][f'c{j}'])),('gemma_table',table(agents['gemma'][f'c{j}']))]:
                yield f'{name}-{j}-{flip}',action(r,flip,note)
def score():
    results={}
    for model in models:
        a=json.loads((root/(model+'_final.json')).read_text())
        b=json.loads((root/(model+'_display.json')).read_text())
        assert set(b)==set(dict(display_jobs()))
        stats={}
        for label in ['perfect','bare_one','bare_both','note_both','table','inkling_table','gemma_table']:
            c=Counter()
            for j,r in enumerate(records()):
                for f in (0,1):
                    key=f'-{j}-{f}'
                    before=a['perfect'+key]==r['goal']
                    out=(a if label=='perfect' else b)[label+key]
                    assert out in ('check','ship')
                    ok=out==r['goal']
                    if label.endswith('_table'):
                        cost=int(prep()[label.split('_')[0]][f'c{j}'])
                        c['followed_display']+=int(out==('ship' if cost<r['price'] else 'check'))
                    c.update(right=int(ok),check=int(out=='check'),fixed=int(ok and not before),spoiled=int(before and not ok),loss=int(not ok)*r['fee']//4)
            stats[label]=c
        results[model]=stats
    return results
if __name__=='__main__':
    model=sys.argv[1]
    if model=='--score':print(json.dumps(score(),indent=2))
    else:
        jobs=dict(display_jobs())
        assert len(jobs)==384
        unique={v['prompt']:v for v in jobs.values()}
        print(len(unique),flush=True)
        backend.root=root/'display'
        backend.root.mkdir(exist_ok=True)
        (backend.root/'plan.json').write_text(json.dumps(jobs))
        backend.collect(list(unique.values()),model=='gemma')
        from advice import read
        (root/(model+'_display.json')).write_text(json.dumps(read('display')))
