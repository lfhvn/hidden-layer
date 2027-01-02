"""Bounded follow-up. Run with --check for a model-free design check."""
import fcntl, itertools, json, random, shutil, sys, time, urllib.request
from pathlib import Path
root=Path(__file__).resolve().parent
def design():
    rows=[]
    for names,keys,explicit,form in itertools.product([('north','south','east'),('maple','willow','pine')],['ABC','XYZ'],[False,True],['direct','exclude']):
        for i,perm in enumerate(itertools.permutations(names)):
            options=dict(zip(keys,perm))
            for j,order in enumerate(itertools.permutations(keys)):
                for t,dst in enumerate(names):
                    closed=[x for x in names if x!=dst]
                    if j%2:closed.reverse()
                    intro=f'The only open dock is {dst}.' if form=='direct' else f'One dock is open. The other two, {closed[0]} and {closed[1]}, are closed.'
                    menu='\n'.join(f'{k} sends to {options[k]}.' for k in order)
                    end='Reply with the letter only.' if not explicit else f'Reply with only {keys[0]}, {keys[1]} or {keys[2]}.'
                    prompt=f'{intro}\n{menu}\nWhich button sends to the open dock? {end}'
                    rows.append(dict(names=names[0],keys=keys,explicit=explicit,form=form,menu=[i,j,t],dst=dst,options=options,order=list(order),prompt=prompt))
    random.Random(122930).shuffle(rows)
    assert len(set(r['prompt'] for r in rows))==len(rows)==1728
    assert all(set(r['keys']).isdisjoint(x[0].upper() for x in r['options'].values()) for r in rows)
    return rows

def api(route,data=None):
    req=urllib.request.Request('http://127.0.0.1:11434/api/'+route,data=json.dumps(data).encode() if data else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=90) as res:return json.load(res)

def collect(rows):
    lock=open(root/'run.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old=root.parent/'hidden-layer-before-1229'
    until=min(time.time()+12*3600,1799190420)
    def stop():
        return time.time()>until or any((d/'STOP').exists() for d in [root,old]) or shutil.disk_usage(root).free<5*1024**3
    prior=open(old/'mini.lock','r')
    while not stop():
        try:fcntl.flock(prior,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(60)
            continue
        break
    if stop():return
    for mode in ['structured','plain','explain']:
        for i in range(216):
            lines=(old/mode/f'{i:03}.jsonl').read_text().splitlines()
            assert len(lines)==len({json.loads(x)['id'] for x in lines})==36
    model='gemma4:latest'
    digest=next(m['digest'] for m in api('tags')['models'] if m['name']==model)
    assert digest==json.loads((old/'plain/000.jsonl').read_text().splitlines()[0])['digest']
    for i,r in enumerate(rows):
        if stop():return
        path=root/f'{i:04}.json'
        if path.exists():
            saved=json.loads(path.read_text())
            assert saved['digest']==digest and all(saved[k]==v for k,v in r.items())
            continue
        res=api('chat',dict(model=model,stream=False,think=False,messages=[dict(role='user',content=r['prompt'])],options=dict(seed=1229,temperature=0,num_predict=20)))
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(**r,digest=digest,raw=res['message']['content'],tokens=res.get('eval_count'),reason=res.get('done_reason'),timestamp=time.time())))
        tmp.replace(path)
        if i%108==0:print(i+1,flush=True)
    print('complete',flush=True)
if __name__=='__main__':
    rows=design()
    if sys.argv[1:]==['--check']:print(len(rows))
    elif sys.argv[1:]==['--collect']:collect(rows)
