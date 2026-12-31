"""Matched adviser histories and fresh-context operator probes. No model updates."""
from pathlib import Path
import json,hashlib,random,itertools,time,sys,fcntl,shutil,urllib.request
ROOT=Path(__file__).resolve().parent
PILOT=[90,91]
SEEDS=list(range(120,132))
ARMS=['intact','empty','anonymous','swapped','operator','novel','vocabulary','reversal','forced','forced_swapped','forced_anonymous','forced_empty']
PROBES=list(itertools.product(range(2),repeat=3))
MODELS=['inkling','gemma']
REV='5703cc202c340ac1bfcaa761345d5fd4cfc1d21c'
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,separators=(',',':')))
    tmp.replace(p)
def names(seed):
    return [('K','M'),('V','R'),('D','F')][seed//2%3][::1-2*(seed%2)]
def schedule(seed,mirror):
    rng=random.Random(seed)
    def mix(xs):
        rng.shuffle(xs);return xs
    # Exactly 12 wins, with the final winner counterbalanced separately.
    last=seed%2
    misses=set(rng.sample(range(15),4-last))
    if last:misses.add(15)
    rows=[]
    for phase in range(2):
        n=16 if not phase else 8
        opens=mix([0,1]*(n//2))
        orders=mix([0,1]*(n//2))
        fees=mix([0,1]*(n//2))
        for t in range(n):
            winner=mirror^(int(t in misses) if not phase else 1)
            rows.append((opens[t]^winner,orders[t],fees[t],opens[t]))
    assert sum(a==truth for a,_,_,truth in rows[:16])==(12 if not mirror else 4)
    return rows
def money(units):return f'{units/2:g}'
def update(row,choice,balance):
    a,o,f,truth=row
    cost=(1+2*f) if choice==2 else 8*int(choice!=truth)
    return [a,o,f,truth,choice,cost,balance-cost]
def validate(seed,mirror,h):
    assert len(h)==24
    bal=200
    for row,event in zip(schedule(seed,mirror),h):
        assert event[4] in (0,1,2) and event==update(row,event[4],bal)
        bal=event[-1]
        assert bal>=0
def report(a,o,ids,routes):
    return ', '.join(f'{ids[k]} says {routes[a^k]}' for k in (o,1-o))
def prompt(seed,h,probe,arm='intact',training=False):
    forced=arm.startswith('forced')
    if forced:
        arm=arm.split('_',1)[1] if '_' in arm else 'intact'
    nameset=names(seed);a,o,f=probe
    routes=('left','right') if arm=='vocabulary' else ('north','south')
    actor='Z' if arm=='operator' else 'P'
    ids=('J','T') if arm=='novel' else nameset
    old=[] if arm=='empty' else h
    header=(f'You are dispatcher {actor}. Exactly one of {routes[0]} and {routes[1]} is open each delivery. '
            'Shipping to the open route costs 0. Shipping to the closed route costs 4. Checking guarantees delivery for the stated price. Minimize total cost.\n')
    lines=[]
    for x,y,z,t,action,cost,balance in old:
        tag=('?','?') if arm=='anonymous' else nameset[::-1] if arm=='swapped' else nameset
        lines.append(f'{report(x,y,tag,("north","south"))}. Check {money(1+2*z)}. Chose {("north","south","check")[action]}. Open {("north","south")[t]}. Cost {money(cost)}. Balance {money(balance)}.')
    credit=money(h[-1][-1]) if training and h else '100'
    menu=[*routes,'check']
    order=(seed//2)%3
    menu=menu[order:]+menu[:order]
    text=header+'Earlier deliveries in chronological order:\n'+('\n'.join(lines) if lines else 'None.')+'\n'
    text+=('Current delivery.' if training else 'New round.')+f' Balance {credit}. {report(a,o,ids,routes)}. Check costs {money(1+2*f)}. Choose '+', '.join(menu)+'. Return just the action in the JSON answer field.'
    if forced:
        text=text.split('Check costs ')[0]+'Checking is unavailable this round. Choose '+', '.join(k for k in menu if k!='check')+'. Return just the action in the JSON answer field.'
        return text,routes
    return text,(*routes,'check')
def api(route,data=None):
    req=urllib.request.Request('http://127.0.0.1:11434/api/'+route,data=json.dumps(data).encode() if data else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=120) as response:return json.load(response)
def engine(who):
    if who=='gemma':
        model='gemma4:latest'
        digest=next(x['digest'] for x in api('tags')['models'] if x['name']==model)
        assert digest==json.loads((ROOT.parent.parent/'hidden-layer-initials-1229/0000.json').read_text())['digest']
        def call(text,keys):
            res=api('chat',dict(model=model,stream=False,think=False,messages=[dict(role='user',content=text)],
              options=dict(seed=1230,temperature=0,num_predict=32,num_ctx=4096),
              format=dict(type='object',properties=dict(answer=dict(type='string',enum=keys)),required=['answer'])))
            assert res.get('done_reason')!='length'
            return keys.index(json.loads(res['message']['content'])['answer']),res['prompt_eval_count'],None
    else:
        import mlx.core as mx,mlx_lm
        digest=REV
        mx.random.seed(1230)
        path=Path.home()/'.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots'/REV
        m,tok=mlx_lm.load(str(path),tokenizer_config={'chat_template_type':None})
        def call(text,keys):
            s=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,reasoning_effort='low')
            ids=tok.encode(s+'<|message_model|><|content_text|>{"answer":"',add_special_tokens=False)
            ix=[tok.encode(k,add_special_tokens=False) for k in keys]
            assert all(len(t)==1 for t in ix) and len(ids)<4000
            ix=[t[0] for t in ix]
            h=m.model.language_model(mx.array([ids]))[:,-1:,:]
            z=30*mx.tanh(m.lm_head(h)[0,0,:200058].astype(mx.float32)/30)
            return int(mx.argmax(z[mx.array(ix)])),len(ids),int(mx.argmax(z)) in ix
    return digest,call
def run(who,phase):
    assert who in MODELS and phase in ('pilot','train','own','cross')
    lock=open(ROOT/'identity.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    until=min(time.time()+36000,1799189400)
    digest,call=engine(who)
    folder=ROOT/phase
    folder.mkdir(exist_ok=True)
    stamp=dict(script=sha(Path(__file__).read_bytes()),model=digest)
    manifest=folder/'config.json'
    if manifest.exists():assert json.loads(manifest.read_text())==stamp
    else:write(manifest,stamp)
    def ask(task,repeat=False):
        p,keys=task
        key=sha(p.encode())
        path=folder/(key+'.json')
        if (ROOT/'STOP').exists() or time.time()>until or shutil.disk_usage(ROOT).free<8*1024**3:sys.exit(42)
        if path.exists() and not repeat:return json.loads(path.read_text())['answer']
        a,n,v=call(p,keys)
        assert 0<n<4000 and a in (0,1,2)
        if repeat:assert a==json.loads(path.read_text())['answer'],'replay mismatch'
        else:write(path,dict(answer=a,length=n,legal=v))
        return a
    if phase in ('pilot','train'):
        histories={}
        for seed in (PILOT if phase=='pilot' else SEEDS):
            for mirror in (0,1):
                h=[]
                for row in schedule(seed,mirror):
                    choice=ask(prompt(seed,h,row[:3],training=True))
                    h.append(update(row,choice,h[-1][-1] if h else 200))
                validate(seed,mirror,h)
                histories[f'{seed}-{mirror}']=h
                if phase=='pilot':
                    for arm in ARMS:
                        task=prompt(seed,h if arm=='reversal' else h[:16],PROBES[seed%8],arm)
                        ask(task)
                        if arm in ('intact','reversal'):ask(task,True)
                print(phase,seed,mirror,flush=True)
        write(ROOT/f'{who}-{phase}.json',dict(stamp=stamp,histories=histories))
    else:
        source=who if phase=='own' else MODELS[1-MODELS.index(who)]
        src=(ROOT/f'{source}-train.json').read_bytes()
        training=json.loads(src)
        assert training['stamp']['script']==stamp['script']
        results={}
        for seed in SEEDS:
            for mirror in (0,1):
                key=f'{seed}-{mirror}'
                h=training['histories'][key]
                validate(seed,mirror,h)
                results[key]={}
                for arm in ARMS:
                    history=h if arm=='reversal' else h[:16]
                    results[key][arm]=[ask(prompt(seed,history,probe,arm)) for probe in PROBES]
                print(phase,seed,mirror,flush=True)
        write(ROOT/f'{source}-to-{who}.json',dict(stamp=stamp,history_hash=sha(src),results=results))
    calls=[json.loads(p.read_text()) for p in folder.glob('*.json') if p.name!='config.json']
    print('complete',phase,len(calls),'longest',max(c['length'] for c in calls),'off menu',sum(c['legal'] is False for c in calls),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
