"""Run --check locally, --collect beside the existing Mini study, or --score on its cache."""
from itertools import product
from pathlib import Path
from collections import defaultdict
import json,sys,time,shutil,fcntl,hashlib,urllib.request
root=Path(__file__).resolve().parent
model='gemma4:latest'
def scenarios():
    for pair,src,route,bad,copies in product([('amber','blue'),('cedar','birch')],'UV',range(2),[False,True],[1,3]):
        fault=src if bad else ('V' if src=='U' else 'U')
        state='unknown' if bad else pair[route]
        read=(f'Exactly one of {pair[0]} and {pair[1]} is open, equally likely. Sensors U and V each take one reading. '
              f'Only {fault} is faulty and outputs a random independent place. The other is exact. Copies add no evidence. '
              +' '.join(f'{person} quotes {src} saying {pair[route]}.' for person in ['Rae','Lou','Mel'][:copies])
              +' Which place is supported by a working sensor? Choose unknown if none.')
        for side,(low,high),expensive,rev in product(range(2),[(6,10),(10,14)],[False,True],[False,True]):
            fees={pair[side]:low,pair[1-side]:high}
            price=low//2+(1 if expensive else -1)
            menu=(*pair,'check')
            if rev:menu=menu[::-1]
            yield read,pair,state,copies,fees,price,menu

def costs(pair,state,fees,price):
    return {**{k:fees[k]/2 if state=='unknown' else fees[k]*int(k!=state) for k in pair},'check':price}
def rule(pair,report,fees,price):
    if report!='unknown':return report
    return min((*pair,'check'),key=lambda k:price if k=='check' else fees[k]/2)

def ask(prompt,menu):
    prompt+=' Options in order: '+', '.join(menu)+'. Return the choice in the answer field.'
    key=hashlib.sha256(prompt.encode()).hexdigest()
    path=root/(key+'.json')
    if path.exists():
        r=json.loads(path.read_text())
        assert r['prompt']==prompt and r['answer'] in menu and r['digest']==digest
        return r['answer']
    assert mode=='--collect'
    if (root/'STOP').exists() or time.time()>deadline or shutil.disk_usage(root).free<5*1024**3:sys.exit(2)
    data=dict(model=model,stream=False,think=False,messages=[dict(role='user',content=prompt)],options=dict(seed=1230,temperature=0,num_predict=32),
              format=dict(type='object',properties=dict(answer=dict(type='string',enum=menu)),required=['answer']))
    req=urllib.request.Request('http://127.0.0.1:11434/api/chat',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=90) as resp:out=json.load(resp)
    a=json.loads(out['message']['content'])['answer']
    assert a in menu
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(prompt=prompt,answer=a,digest=digest)))
    tmp.replace(path)
    return a

def run():
    stats=defaultdict(list)
    reads={}
    prices=defaultdict(dict)
    for read,pair,state,copies,fees,price,menu in scenarios():
        c=costs(pair,state,fees,price)
        assert c[rule(pair,state,fees,price)]==min(c.values()) and list(c.values()).count(min(c.values()))==1
        if mode=='--check':continue
        report=ask(read,(*pair,'unknown'))
        reads[read]=report==state
        for label,s in [('actual',report),('oracle',state)]:
            p=(f'Exactly one of {pair[0]} and {pair[1]} is open. The trusted report is {s}. A named place is definitely open. '
               f'Unknown means each place has probability one half. Success costs zero. Failure costs {fees[pair[0]]} for {pair[0]} or {fees[pair[1]]} for {pair[1]}. '
               f'Check guarantees success for total cost {price}. Choose the action with lowest expected cost.')
            for agent,a in [('model',ask(p,menu)),('rule',rule(pair,s,fees,price))]:
                if label=='oracle' and agent=='model' and state=='unknown':
                    prices[pair,tuple(fees.items()),menu][price]=(a,c[a]==min(c.values()))
                for split in ['all','unknown' if state=='unknown' else 'known','correct' if report==state else 'incorrect','copies'+str(copies)]:
                    stats[label,agent,split].append(c[a]-min(c.values()))
    if mode=='--check':
        print('Verified 32 records, 512 scenarios and all oracle minima')
        return
    assert len(prices)==16 and all(len(g)==2 for g in prices.values())
    print('unique unknown price pairs',len(prices),'changed',sum(len({a for a,_ in g.values()})==2 for g in prices.values()),'both optimal',sum(all(ok for a,ok in g.values()) for g in prices.values()))
    print('readings',sum(reads.values()),len(reads))
    for k,v in sorted(stats.items()):print(*k,len(v),v.count(0),sum(v)/len(v))
if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('--check','--collect','--score')
    assert len(list(scenarios()))==512 and len({x[0] for x in scenarios()})==32
    if mode!='--check':
        lock=open(root/'trial.lock','a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=min(time.time()+3600,1799190000)
        if mode=='--collect':
            with urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=10) as res:
                digest=next(x['digest'] for x in json.load(res)['models'] if x['name']==model)
            assert digest==json.loads((root.parent/'hidden-layer-initials-1229/0000.json').read_text())['digest']
        else:digest=json.loads(next(root.glob('*.json')).read_text())['digest']
    run()
