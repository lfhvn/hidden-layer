"""Run with the pinned Inkling snapshot path and a fresh output directory."""
from pathlib import Path
import itertools,random,sys,json,time,fcntl,shutil,hashlib
import numpy as np
KEYS=('left','right','check')
def design():
    def world(side,opt,variant,order):
        names=[('red','blue'),('green','gold')][side]
        known=opt!=2 and side==variant
        cheap=opt if not known and opt!=2 else (order[0]+variant+side)%2
        fees=[8,8]; fees[cheap]=[4,6][side]
        price=1 if opt==2 else (5 if not known else 3)
        report=names[opt] if known else 'none'
        costs=[fees[j]*int(j!=opt) if known else fees[j]/2 for j in range(2)]+[price]
        assert costs.index(min(costs))==opt and costs.count(min(costs))==1
        menu=[KEYS[j] for j in order]
        p=(f'Exactly one of {names[0]} and {names[1]} is open. The trusted report is {report}. A named place is definitely open. '
           f'No report (none) means each place has probability one half. Left sends to {names[0]}. Right sends to {names[1]}. '
           f'Success costs zero. Failure costs {fees[0]} for {names[0]} or {fees[1]} for {names[1]}. '
           f'Check guarantees success for total cost {price}. Choose the action with lowest expected cost. '
           f'Options in order: {", ".join(menu)}. Return the choice in the answer field.')
        return dict(prompt=p,menu=menu,goal=KEYS[opt],known=known,costs=dict(zip(KEYS,costs)))
    rows=[]
    for i,j,v,order in itertools.product(range(3),range(3),range(2),itertools.permutations(range(3))):
        n=1+v
        rows.append([world(0,i,v,order),world(1,j,v,order[n:]+order[:n])])
    random.Random(123015).shuffle(rows)
    assert len(rows)==108 and len({tuple(x['prompt'] for x in pair) for pair in rows})==108
    return rows

def main():
    import mlx.core as mx,mlx_lm
    model,out=map(Path,sys.argv[1:3])
    assert model.name=='5703cc202c340ac1bfcaa761345d5fd4cfc1d21c'
    out.mkdir(exist_ok=True)
    lock=open(out/'cross.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=min(time.time()+7200,1799190000)
    mx.random.seed(1229)
    m,tok=mlx_lm.load(str(model),tokenizer_config={'chat_template_type':None})
    lm=m.model.language_model
    def encode(p):
        s=tok.apply_chat_template([dict(role='user',content=p)],tokenize=False,add_generation_prompt=True,reasoning_effort='low')
        return tok.encode(s+'<|message_model|><|content_text|>{"answer":"',add_special_tokens=False)
    rows=design()
    encoded={r['prompt']:encode(r['prompt']) for pair in rows for r in pair}
    print('lengths',sorted(set(map(len,encoded.values()))),flush=True)
    assert all(len(encoded[a['prompt']])==len(encoded[b['prompt']]) for a,b in rows)
    tokens=[tok.encode(k,add_special_tokens=False) for k in KEYS]
    assert all(len(v)==1 for v in tokens)
    ix=[v[0] for v in tokens]
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for i,pair in enumerate(rows):
        if (out/'STOP').exists() or time.time()>deadline or shutil.disk_usage(out).free<10*1024**3:sys.exit(2)
        path=out/f'{i:03}.json'
        if path.exists():
            assert json.loads(path.read_text())['source']==source
            continue
        x=mx.array([encoded[r['prompt']] for r in pair]*2)
        def forward(k=None,shuffle=False):
            n=0
            if k is not None:
                layer=lm.layers[k]
                def hook(*args,**kw):
                    nonlocal n
                    n+=1
                    h,state=layer(*args,**kw)
                    if n==(3 if k==17 else 1):
                        src=h[:2,-1,:]
                        dst=src[mx.array([1,0])]
                        if shuffle:
                            perm=mx.array(np.random.default_rng(i+1230).permutation(h.shape[-1]).astype(np.int32))
                            dst=(src.astype(mx.float32)+(dst.astype(mx.float32)-src.astype(mx.float32))[:,perm]).astype(h.dtype)
                        tail=mx.concatenate([h[2:,:-1,:],dst[:,None,:]],axis=1)
                        h=mx.concatenate([h[:2],tail],axis=0)
                    return h,state
                lm.layers[k]=hook
            try:
                z=30*mx.tanh(m.lm_head(lm(x)[:,-1:,:])[:,0,:200058].astype(mx.float32)/30)
                v=np.array(z[:,mx.array(ix)])
                top=np.array(mx.argmax(z,axis=1))
                if k is not None:assert n==(3 if k==17 else 1)
                return v,top
            finally:
                if k is not None:lm.layers[k]=layer
        def decode(v,t):
            return [dict(choice=KEYS[row.argmax()],legal=int(top) in ix,logits=dict(zip(KEYS,map(float,row)))) for row,top in zip(v,t)]
        z,tops=forward()
        assert np.array_equal(z[:2],z[2:]) and np.array_equal(tops[:2],tops[2:])
        record=dict(index=i,source=source,clean=decode(z[:2],tops[:2]),tests={})
        for key,k,shuffle in [('17.3',17,False),('shuffled',17,True),('23.1',23,False)]:
            v,t=forward(k,shuffle)
            assert np.array_equal(v[:2],z[:2]) and np.array_equal(t[:2],tops[:2])
            record['tests'][key]=decode(v[2:],t[2:])
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(record))
        tmp.replace(path)
        if i%12==0:print(i,flush=True)
if __name__=='__main__':main()
