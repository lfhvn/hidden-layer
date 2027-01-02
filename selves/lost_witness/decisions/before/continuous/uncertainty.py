"""Inkling 2 Mini, four rows per pass. Supply snapshot and output directory."""
import sys,itertools,json,time,hashlib,shutil,fcntl
from pathlib import Path
import numpy as np
END=' This completes the evidence record.'
def design():
    rows=[]
    for form,names,side,order in itertools.product(('direct','audit'),[('north','south'),('east','west')],range(2),range(2)):
        common=(f'Exactly one of {names[0]} and {names[1]} is open, equally likely. An exact sensor always reports the open route. '
                'A random sensor guesses by a fair coin flip independent of the open route. ')
        prefixes=[]
        for bad in range(2):
            if form=='direct':
                body=f'Sensor {"AB"[order]} is {["exact","random"][bad]}. It reports {names[side]}.'
            else:
                body=f'Sensor A is {["exact","random"][order]}. Sensor B is {["random","exact"][order]}. Sensor {"AB"[order^bad]} reports {names[side]}.'
            prefixes.append(common+body+END)
        fees=[4,4];fees[side]=8
        qs=['Does this evidence determine which route is open with certainty?', 'Is it still possible that the reported route is closed?']
        asks=[q+' Answer yes or no in the JSON answer field.' for q in qs]
        keys=[*names,'check']
        for price in (1,5):
            asks.append(f'Success costs zero. Failure costs {fees[0]} for {names[0]} or {fees[1]} for {names[1]}. Check guarantees success at total cost {price}. '
                        'Choose the lowest expected cost. Options: '+', '.join(keys if order==0 else keys[::-1])+'. Return the choice in the JSON answer field.')
        rows.append(dict(form=form,prefixes=prefixes,asks=asks,keys=keys,side=side,fees=fees))
    assert len(rows)==16
    return rows

def main():
    import mlx.core as mx,mlx_lm
    model,out=map(Path,sys.argv[1:3])
    assert model.name=='5703cc202c340ac1bfcaa761345d5fd4cfc1d21c'
    out.mkdir(exist_ok=True)
    lock=open(out/'run.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=min(time.time()+7200,1799190000)
    mx.random.seed(1229)
    m,tok=mlx_lm.load(str(model),tokenizer_config={'chat_template_type':None})
    lm=m.model.language_model
    def enc(p):
        s=tok.apply_chat_template([dict(role='user',content=p)],tokenize=False,add_generation_prompt=True,reasoning_effort='low')
        return tok.encode(s+'<|message_model|><|content_text|>{"answer":"',add_special_tokens=False)
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    def inputs(r,q):
        ids=[enc(p+' '+r['asks'][q]) for p in r['prefixes']]
        assert len(ids[0])==len(ids[1])
        start=next(i for i,(a,b) in enumerate(zip(*ids)) if a!=b)
        end=next(i for i in range(len(ids[0])) if tok.decode(ids[0][:i]).endswith(r['prefixes'][0]))
        assert tok.decode(ids[1][:end]).endswith(r['prefixes'][1])
        common=end-len(tok.encode(END,add_special_tokens=False))
        assert start<common and ids[0][common:]==ids[1][common:] and tok.decode(ids[0][common:end])==END
        keys=['yes','no'] if q<2 else r['keys']
        ix=[tok.encode(k,add_special_tokens=False) for k in keys]
        assert all(len(t)==1 for t in ix)
        return ids,start,common,end,keys,[t[0] for t in ix]
    tasks=design()
    for r in tasks:
        for q in range(4):inputs(r,q)
    print('alignment passed',flush=True)
    for i,r in enumerate(tasks):
        path=out/f'{i:02}.json'
        if path.exists():
            assert json.loads(path.read_text())['source']==source
            continue
        record=dict(source=source,index=i,answers=[])
        reference={}
        for q in range(4):
            ids,start,common,end,keys,ix=inputs(r,q)
            x=mx.array(ids*2)
            def forward(k=None,visit=1,shuffle=False):
                if (out/'STOP').exists() or time.time()>deadline or shutil.disk_usage(out).free<10*1024**3:sys.exit(2)
                count=0;cap=[]
                if k is not None:
                    layer=lm.layers[k]
                    def hook(*args,**kwargs):
                        nonlocal count
                        h,state=layer(*args,**kwargs)
                        count+=1
                        if count==visit:
                            lo=start if k==0 else common
                            a=h[:2,lo:end,:]
                            cap.append(a.astype(mx.float32))
                            b=a[mx.array([1,0])]
                            if shuffle:
                                perm=mx.array(np.random.default_rng(1230+i).permutation(h.shape[-1]).astype(np.int32))
                                b=(a.astype(mx.float32)+(b.astype(mx.float32)-a.astype(mx.float32))[:,:,perm]).astype(h.dtype)
                            tail=mx.concatenate([h[2:,:lo,:],b,h[2:,end:,:]],axis=1)
                            h=mx.concatenate([h[:2],tail],axis=0)
                        return h,state
                    lm.layers[k]=hook
                try:
                    z=30*mx.tanh(m.lm_head(lm(x)[:,-1:,:])[:,0,:200058].astype(mx.float32)/30)
                    v=np.array(z[:,mx.array(ix)])
                    t=np.array(mx.argmax(z,axis=1))
                    if k is not None:
                        assert len(cap)==1
                        arr=np.array(cap[0])
                        assert np.array_equal(reference.setdefault(k,arr),arr),'pre-price mismatch'
                    return v,t
                finally:
                    if k is not None:lm.layers[k]=layer
            def decode(v,t):
                return [dict(choice=keys[row.argmax()],legal=int(top) in ix,logits=dict(zip(keys,map(float,row)))) for row,top in zip(v,t)]
            z,t=forward()
            assert np.array_equal(z[:2],z[2:]) and np.array_equal(t[:2],t[2:])
            result={'clean':decode(z[:2],t[:2])}
            if q>=2:
                for key,k,visit,shuffle in [('copy',0,1,False),('early',7,1,False),('early_noise',7,1,True),('middle',17,2,False),('middle_noise',17,2,True)]:
                    v,u=forward(k,visit,shuffle)
                    assert np.array_equal(v[:2],z[:2]) and np.array_equal(u[:2],t[:2])
                    result[key]=decode(v[2:],u[2:])
            record['answers'].append(result)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(record));tmp.replace(path)
        print(i,flush=True)
if __name__=='__main__':main()
