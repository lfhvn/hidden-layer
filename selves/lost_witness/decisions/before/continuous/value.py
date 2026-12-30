"""Generate stimuli with --build, then use --mini or --inkling SNAPSHOT, then run value_score.py."""
import json,sys,time,random,shutil,fcntl,urllib.request
from pathlib import Path
from collections import Counter,defaultdict
root=Path(__file__).resolve().parent
def build():
    from uncertainty import design
    rows=[]
    for i,r in enumerate(design()):
        for bad,prefix in enumerate(r['prefixes']):
            base=dict(pair=i,bad=bad,form=r['form'])
            for opposite in (0,1):
                route=r['keys'][r['side']^opposite]
                text=f' What is the probability that {route} is open? Choose zero, half or one.'
                rows.append(dict(**base,kind='forecast',other=opposite,prompt=prefix+text,keys=['zero','half','one'],goal='half' if bad else ('zero' if opposite else 'one')))
            for price in (1,3,5):
                for display in (0,1):
                    for flip in (0,1):
                        route=r['keys'][1-r['side']]
                        cost=2 if bad else 4
                        text=f' You can ship to {route} only. Shipping costs 0 if open and 4 if closed. Checking guarantees delivery for total cost {price}.'
                        if display:text+=f' Expected costs are ship = {cost} and check = {price}.'
                        keys=['ship','check'][::1-2*flip]
                        text+=' Minimize expected cost. Choose '+' or '.join(keys)+'.'
                        rows.append(dict(**base,kind='choice',price=price,display=display,flip=flip,prompt=prefix+text,keys=keys,goal='ship' if cost<price else 'check',gap=abs(cost-price)))
    assert len(rows)==len(set(x['prompt'] for x in rows))==448
    random.Random(123017).shuffle(rows)
    (root/'tasks.json').write_text(json.dumps(rows))
def api(url,data=None):
    req=urllib.request.Request('http://127.0.0.1:11434/api/'+url,data=json.dumps(data).encode() if data else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=90) as resp:return json.load(resp)
def collect(tasks,mini):
    lock=open(root/'value.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=min(time.time()+1800,1799190000)
    if mini:
        model='gemma4:latest'
        digest=next(x['digest'] for x in api('tags')['models'] if x['name']==model)
        assert digest==json.loads((root.parent/'hidden-layer-initials-1229/0000.json').read_text())['digest']
    else:
        import mlx.core as mx,mlx_lm
        digest=Path(sys.argv[2]).name
        assert digest=='5703cc202c340ac1bfcaa761345d5fd4cfc1d21c'
        mx.random.seed(1229)
        m,tok=mlx_lm.load(sys.argv[2],tokenizer_config={'chat_template_type':None})
    for i,r in enumerate(tasks):
        if time.time()>deadline or (root/'STOP').exists() or shutil.disk_usage(root).free<5*1024**3:sys.exit(2)
        path=root/f'{i:03}.json'
        if path.exists():
            saved=json.loads(path.read_text())
            assert saved['digest']==digest and saved['task']==r
            continue
        keys=r['keys']
        p=r['prompt']+' Return the choice in the JSON answer field.'
        if mini:
            data=dict(model=model,stream=False,think=False,messages=[dict(role='user',content=p)],options=dict(seed=1230,temperature=0,num_predict=32),format=dict(type='object',properties=dict(answer=dict(type='string',enum=keys)),required=['answer']))
            a=json.loads(api('chat',data)['message']['content'])['answer']
            valid=None
        else:
            s=tok.apply_chat_template([dict(role='user',content=p)],tokenize=False,add_generation_prompt=True,reasoning_effort='low')
            ids=tok.encode(s+'<|message_model|><|content_text|>{"answer":"',add_special_tokens=False)
            ix=[tok.encode(k,add_special_tokens=False) for k in keys]
            assert all(len(v)==1 for v in ix)
            ix=[v[0] for v in ix]
            h=m.model.language_model(mx.array([ids]*4))[:,-1:,:]
            z=30*mx.tanh(m.lm_head(h)[:,0,:200058].astype(mx.float32)/30)
            assert bool(mx.all(z[:,mx.array(ix)]==z[0,mx.array(ix)]))
            a=keys[int(mx.argmax(z[0,mx.array(ix)]))]
            valid=int(mx.argmax(z[0])) in ix
        assert a in keys
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(task=r,digest=digest,answer=a,valid=valid)))
        tmp.replace(path)
        if i%64==0:print(i,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--build':build()
    elif sys.argv[1] in ('--mini','--inkling'):collect(json.loads((root/'tasks.json').read_text()),sys.argv[1]=='--mini')
