"""Inkling 2 Mini MLX trace. Arguments: model directory, output folder, optional archived JSONL."""
import sys,json,random,time,shutil,fcntl,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from check_local import reordered
SITES=['7.1','17.1','7.2','17.2','7.3','17.3','23.1']
def pairs():
    groups=defaultdict(dict)
    for r in reordered():
        a,b=r['prompt'].split('Costs for this report: ')
        c,d=b.split('. Choose the action')
        groups[a,tuple(sorted(c.split(', '))),d][r['cost_position']]=r
    rows=[(g[1],g[2]) for g in groups.values()]
    assert len(rows)==96
    random.Random(123012).shuffle(rows)
    return rows

def run():
    import mlx.core as mx, mlx_lm
    model,out=map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True)
    lock=open(out/'trace.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=min(time.time()+8*3600,1799190000)
    archive={r['prompt']:r for r in map(json.loads,Path(sys.argv[3]).read_text().splitlines())} if len(sys.argv)>3 else {}
    if archive:assert len(archive)==192 and all(r['meta']['revision']==model.name for r in archive.values())
    def guard():
        if time.time()>deadline or (out/'STOP').exists() or shutil.disk_usage(out).free<10*1024**3:sys.exit(2)
    mx.random.seed(1229)
    m,tok=mlx_lm.load(str(model),tokenizer_config={'chat_template_type':None})
    lm=m.model.language_model
    layers=list(lm.layers)
    def encode(p):
        s=tok.apply_chat_template([dict(role='user',content=p)],tokenize=False,add_generation_prompt=True,reasoning_effort='low')
        return tok.encode(s+'<|message_model|><|content_text|>{"answer":"',add_special_tokens=False)
    fingerprint=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for i,(a,b) in enumerate(pairs()):
        guard()
        path=out/f'{i:03}.json'
        if path.exists():
            assert json.loads(path.read_text())['source']==fingerprint
            continue
        assert a['options']==b['options'] and a['state']==b['state']
        ids=[encode(r['prompt']) for r in (a,b)]
        assert len(ids[0])==len(ids[1])
        boundary=next(j for j in range(len(ids[0])) if tok.decode(ids[0][:j+1]).endswith(a['prompt'].split('. Choose the action')[0]+'.'))
        assert ids[0][boundary:]==ids[1][boundary:] and tok.decode(ids[1][:boundary+1]).endswith(b['prompt'].split('. Choose the action')[0]+'.')
        labels=list(a['options'])
        tokens=[tok.encode(k,add_special_tokens=False) for k in labels]
        assert all(len(v)==1 for v in tokens)
        ix=[v[0] for v in tokens]
        x=mx.array(ids*5)
        def forward(which=None):
            visits=defaultdict(int)
            bank={}
            def hook(k):
                def call(*args,**kw):
                    h,state=layers[k](*args,**kw)
                    visits[k]+=1
                    key=f'{k}.{visits[k]}'
                    if which=='trace':bank[key]=h[:2,-1,:].astype(mx.float32)
                    if key==which:
                        bank[key]=True
                        base=h[:2]
                        donor=base[mx.array([1,0])]
                        delta=donor[:,-1,:].astype(mx.float32)-base[:,-1,:].astype(mx.float32)
                        perm=mx.array(np.random.default_rng(i+1230).permutation(h.shape[-1]).astype(np.int32))
                        noise=(base[:,-1,:].astype(mx.float32)+delta[:,perm]).astype(h.dtype)
                        def swap(lo,hi):
                            return mx.concatenate([base[:,:lo],donor[:,lo:hi],base[:,hi:]],axis=1)
                        h=mx.concatenate([base,swap(-1,base.shape[1]),swap(boundary,boundary+1),swap(boundary,-1),mx.concatenate([base[:,:-1],noise[:,None,:]],axis=1)],axis=0)
                    return h,state
                return call
            try:
                if which:
                    for k in range(len(layers)):lm.layers[k]=hook(k)
                h=lm(x)[:,-1:,:]
                logits=30*mx.tanh(m.lm_head(h)[:,0,:200058].astype(mx.float32)/30)
                z=logits[:,mx.array(ix)]
                tops=mx.argmax(logits,axis=1)
                mx.eval(z,tops)
                if which=='trace':mx.eval(*bank.values())
                elif which:assert list(bank)==[which]
                return np.array(z),np.array(tops),bank
            finally:
                for k,v in enumerate(layers):lm.layers[k]=v
        z,tops,_=forward()
        assert np.array_equal(z,np.tile(z[:2],(5,1)))
        tz,tt,bank=forward('trace')
        assert np.array_equal(z,tz) and np.array_equal(tops,tt)
        def scores(v,t):
            return [dict(choice=a['options'][labels[int(row.argmax())]],legal=int(top) in ix,
                         logits={a['options'][k]:float(s) for k,s in zip(labels,row)}) for row,top in zip(v,t)]
        result=dict(source=fingerprint,model=model.name,index=i,sites=list(bank),clean=scores(z[:2],tops[:2]),
                    archived=[archive[r['prompt']]['choice'] for r in (a,b)] if archive else [],tests={})
        np.save(out/f'{i:03}.npy',np.stack([np.array(v) for v in bank.values()]))
        for site in SITES:
            guard()
            v,t,_=forward(site)
            assert np.array_equal(v[:2],z[:2]) and np.array_equal(t[:2],tops[:2])
            result['tests'][site]={k:scores(v[j:j+2],t[j:j+2]) for j,k in zip(range(2,10,2),['final','period','suffix','shuffle'])}
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        print(i,result['archived'],[r['choice'] for r in result['clean']],len(bank),flush=True)
if __name__=='__main__':run()
