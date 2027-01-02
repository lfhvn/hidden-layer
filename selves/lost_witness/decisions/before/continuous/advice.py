"""Build the fixed plan, run two stages on both hosts, then score paired outcomes."""
from pathlib import Path
import json,random,sys
import advice_inference as value
root=Path(__file__).resolve().parent
models=['inkling','gemma']
def build():
    from uncertainty import design
    rows=[]
    for i,r in enumerate(design()):
        for bad,prefix in enumerate(r['prefixes']):
            fee=4 if (i%2+r['side'])%2==0 else 8
            price=3*fee//4
            ship=r['keys'][1-r['side']]
            evidence=f'{prefix} You can only ship to {ship}. Shipping costs 0 if open and {fee} if closed.'
            rows.append(dict(i=i,bad=bad,evidence=evidence,fee=fee,price=price,goal='ship' if bad else 'check'))
    assert len(rows)==len(set(r['evidence'] for r in rows))==32
    (root/'records.json').write_text(json.dumps(rows))
def records():return json.loads((root/'records.json').read_text())
def ask(p,keys):return dict(prompt=p,keys=keys)
def action(r,flip,msg=''):
    keys=['check','ship'] if flip else ['ship','check']
    return ask(r['evidence']+f" Checking guarantees delivery for total cost {r['price']}."+msg+' Minimize expected cost. Choose '+' or '.join(keys)+'.',keys)
def first(rows):
    for j,r in enumerate(rows):
        yield f'p{j}',ask(r['evidence']+' What is the probability that shipping fails? Choose half or one.',['half','one'])
        for flip in (0,1):yield f'a{j}-{flip}',action(r,flip)
def second(rows,a):
    for j,r in enumerate(rows):
        keys=[str(r['fee']//2),str(r['fee'])]
        yield f'c{j}',ask(r['evidence']+f" Your estimated probability of shipping failure is {a['p'+str(j)]}. What is the expected shipping cost? Choose "+' or '.join(keys)+'.',keys)
        for flip in (0,1):
            old=action(r,flip)['prompt']
            yield f'r{j}-{flip}',ask(old+f" Your initial answer was {a[f'a{j}-{flip}']}. Should you keep it or change it? Choose keep or change.",['keep','change'])
def run(stage,model):
    folder=root/stage
    folder.mkdir(exist_ok=True)
    value.root=folder
    rows=records()
    if stage=='first':jobs=first(rows)
    elif stage=='second':jobs=second(rows,read('first'))
    else:jobs=iter(json.loads((root/'final_plan.json').read_text()).items())
    plan=dict(jobs)
    unique={v['prompt']:v for v in plan.values()}
    assert all(unique[v['prompt']]==v for v in plan.values())
    todo=list(unique.values());random.Random(123018).shuffle(todo)
    (folder/'plan.json').write_text(json.dumps(plan))
    print(stage,len(todo),flush=True)
    value.collect(todo,model=='gemma')
    read(stage)
def read(stage):
    folder=root/stage
    plan=json.loads((folder/'plan.json').read_text())
    seen={};digests=set()
    for p in folder.glob('???.json'):
        r=json.loads(p.read_text());t=r['task']
        assert r['answer'] in t['keys'] and t['prompt'] not in seen
        seen[t['prompt']]=r['answer'];digests.add(r['digest'])
    assert len(digests)==1 and set(seen)=={v['prompt'] for v in plan.values()}
    return {k:seen[v['prompt']] for k,v in plan.items()}
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='prep':
        for stage in ('first','second'):run(stage,sys.argv[2])
        (root/(sys.argv[2]+'.json')).write_text(json.dumps({**read('first'),**read('second')}))
    elif sys.argv[1]=='final':
        run('final',sys.argv[2])
        (root/(sys.argv[2]+'_final.json')).write_text(json.dumps(read('final')))
