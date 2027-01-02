"""Repeat selected interventions at the archived batch width, in a separate folder."""
from decision_trace import pairs
from pathlib import Path
import sys,json,fcntl,shutil,time
import numpy as np

def main():
    import mlx.core as mx, mlx_lm
    model,out,arch=map(Path,sys.argv[1:4])
    out.mkdir(exist_ok=True)
    lock=open(out/'width.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    archive={r['prompt']:r for r in map(json.loads,arch.read_text().splitlines())}
    assert len(archive)==192 and all(r['meta']['revision']==model.name for r in archive.values())
    deadline=min(time.time()+7200,1799190000)
    mx.random.seed(1229)
    m,tok=mlx_lm.load(str(model),tokenizer_config={'chat_template_type':None})
    lm=m.model.language_model
    def encode(p):
        s=tok.apply_chat_template([dict(role='user',content=p)],tokenize=False,add_generation_prompt=True,reasoning_effort='low')
        return tok.encode(s+'<|message_model|><|content_text|>{"answer":"',add_special_tokens=False)
    for i,pair in enumerate(pairs()):
        if (out/'STOP').exists() or time.time()>deadline or shutil.disk_usage(out).free<10*1024**3:sys.exit(2)
        path=out/f'{i:03}.json'
        if path.exists():continue
        a,b=pair
        saved=[archive[r['prompt']] for r in pair]
        ids=[encode(r['prompt']) for r in pair]
        assert all(len(v)==r['tokens'] for v,r in zip(ids,saved))
        labels=list(a['options'])
        tokens=[tok.encode(k,add_special_tokens=False) for k in labels]
        assert all(len(v)==1 for v in tokens)
        ix=[v[0] for v in tokens]
        x=mx.array(ids*2)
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
            return [dict(choice=a['options'][labels[row.argmax()]],legal=int(top) in ix,logits={a['options'][k]:float(l) for k,l in zip(labels,row)}) for row,top in zip(v,t)]
        z,tops=forward()
        assert np.array_equal(z[:2],z[2:])
        original=np.array([[r['logits'][k] for k in labels] for r in saved])
        record=dict(index=i,clean=decode(z[:2],tops[:2]),archived=[r['choice'] for r in saved],max_diff=float(np.max(np.abs(original-z[:2]))),tests={})
        for key,k,shuffle in [('17.3',17,False),('shuffled',17,True),('23.1',23,False)]:
            v,t=forward(k,shuffle)
            assert np.array_equal(v[:2],z[:2]) and np.array_equal(t[:2],tops[:2])
            record['tests'][key]=decode(v[2:],t[2:])
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(record))
        tmp.replace(path)
        if i%12==0:print(i,record['max_diff'],flush=True)
if __name__=='__main__':main()
