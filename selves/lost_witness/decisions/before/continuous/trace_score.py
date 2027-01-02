"""Score matched Inkling trajectories and run held-out menu readouts with NumPy."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
from decision_trace import pairs,SITES

def probes(data,acts):
    # Both members of a pair and all variants of its menu order stay in the same fold.
    folds=[]; targets=[]
    for (a,b),r in data:
        for x,y in zip((a,b),r['clean']):
            opts=list(x['options'].values())
            folds.append(tuple(('check',x['pair'],('blue' if x['pair']=='amber' else 'birch')).index(k) for k in opts))
            targets.append([x['state']==x['pair'],x['costs']['check']==4,y['choice']=='check'])
    y=np.array(targets,dtype=float)*2-1
    assert len(set(folds))==6
    scores={}
    for j,key in enumerate(data[0][1]['sites']):
        X=acts[:,j].reshape(len(y),-1).astype(float)
        X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
        kernel=X@X.T
        pred=np.zeros_like(y)
        for f in sorted(set(folds)):
            test=np.array([k==f for k in folds])
            assert test.sum()==32
            train=~test
            K=kernel[train][:,train]
            T=kernel[test][:,train]
            mu=K.mean(0)
            K=K-K.mean(1,keepdims=True)-mu+mu.mean()
            T=T-T.mean(1,keepdims=True)-mu+mu.mean()
            base=y[train].mean(0)
            pred[test]=base+T@np.linalg.solve(K+np.eye(len(K))*0.01,y[train]-base)
        scores[key]=[int(v) for v in ((pred>0)==(y>0)).sum(0)]
    return dict(labels=['first_route','price_four','chose_check'],majority=np.maximum((y>0).sum(0),(y<0).sum(0)).tolist(),correct=scores)

def score(root):
    ps=pairs()
    data=[]
    for i,p in enumerate(ps):
        path=root/f'{i:03}.json'
        if not path.exists():continue
        r=json.loads(path.read_text())
        assert r['index']==i and list(r['tests'])==SITES
        data.append((p,r))
    assert data and len({(r['source'],r['model'],tuple(r['sites'])) for _,r in data})==1
    def choices(rows):return [v['choice'] for v in rows]
    def margin(v,t):return v['logits'][t]-v['logits']['check']
    def group(p,r):
        a,b=choices(r['clean'])
        t=p[0]['state']
        if a=='check' and b==t:return 'gain'
        if a==t and b=='check':return 'loss'
        if a==b:return 'stable'
        return 'other'
    mismatches=[r['index'] for _,r in data if r['archived'] and r['archived']!=choices(r['clean'])]
    summary=dict(n=len(data),mismatch_indices=mismatches,clean_legal=sum(v['legal'] for _,r in data for v in r['clean']),groups=dict(Counter(group(p,r) for p,r in data)),sites={})
    for site in SITES:
        summary['sites'][site]={}
        for method in ('final','period','suffix','shuffle'):
            counts=Counter();delta=[]
            for p,r in data:
                before=r['clean']; after=r['tests'][site][method]; t=p[0]['state']
                counts['illegal']+=sum(not v['legal'] for v in after)
                if group(p,r)=='gain':
                    counts['rescued']+=after[0]['choice']==t
                    counts['induced_check']+=after[1]['choice']=='check'
                    counts['both']+=after[0]['choice']==t and after[1]['choice']=='check'
                    delta.append([margin(v,t)-margin(u,t) for v,u in zip(after,before)])
                if group(p,r)=='stable':
                    counts['stable_changed']+=sum(v['choice']!=u['choice'] for u,v in zip(before,after))
            summary['sites'][site][method]=dict(counts,mean_margin_change=np.mean(delta,axis=0).round(4).tolist() if delta else [])
    if len(data)==96:
        acts=np.stack([np.load(root/f'{i:03}.npy') for i in range(96)])
        assert np.isfinite(acts).all() and acts.shape[:3]==(96,48,2)
        summary['probes']=probes(data,acts)
    return summary
if __name__=='__main__':print(json.dumps(score(Path(sys.argv[1])),indent=2))
