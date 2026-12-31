"""Model-free validation and seed-level analysis. Supply the folder with the two histories and four replay files."""
import sys,json,random,statistics as st
from pathlib import Path
from identity import SEEDS,MODELS,ARMS,PROBES,validate,sha,names,update
def interval(values):
    gen=random.Random(123018)
    means=sorted(st.mean(gen.choices(values,k=len(values))) for _ in range(10000))
    return dict(mean=st.mean(values),low=means[249],high=means[9749],seeds=values)
def histories(folder,model):
    data=(folder/f'{model}-train.json').read_bytes()
    rec=json.loads(data)
    costs={k:[] for k in ['actual','always_check','first','recent','cumulative']}
    for seed in SEEDS:
        for m in (0,1):
            h=rec['histories'][f'{seed}-{m}']
            validate(seed,m,h)
            total={k:0 for k in costs}
            hits=0
            for i,e in enumerate(h[:16]):
                a,o,f,t,choice=e[:5]
                recent=(0 if h[i-1][0]==h[i-1][3] else 1) if i else o
                rate=(hits/i) if i else .5
                best=0 if rate>.5 else 1 if rate<.5 else o
                follow=a^best if 4*min(rate,1-rate)<.5+f else 2
                for k,action in dict(actual=choice,always_check=2,first=a^o,recent=a^recent,cumulative=follow).items():
                    total[k]+=update(e[:4],action,200)[5]/2
                hits+=int(a==t)
            for k,v in total.items():costs[k].append(v)
    return sha(data),rec,{k:st.mean(v) for k,v in costs.items()}
def analyze(folder):
    report={}
    for source in MODELS:
        digest,training,costs=histories(folder,source)
        choices={}
        for target in MODELS:
            raw=json.loads((folder/f'{source}-to-{target}.json').read_text())
            assert raw['history_hash']==digest and raw['stamp']['script']==training['stamp']['script']
            choices[target]=raw['results']
        out=dict(mean_training_cost_16=costs)
        for target,res in choices.items():
            rows={}
            for arm in ARMS:
                diffs=[];checks=[0,0];detail=[]
                for seed in SEEDS:
                    rates=[]
                    for m in (0,1):
                        xs=res[f'{seed}-{m}'][arm]
                        assert len(xs)==8 and all(x in (0,1,2) for x in xs)
                        if arm.startswith('forced'):assert xs[::2]==xs[1::2] and 2 not in xs
                        rates.append(sum(x==a for x,(a,o,f) in zip(xs,PROBES))/8)
                        for x,(a,o,f) in zip(xs,PROBES):
                            checks[f]+=int(x==2)
                            detail.append((seed,m,a,o,f,x))
                    diffs.append(rates[0]-rates[1])
                assert arm not in ('empty','forced_empty') or all(v==0 for v in diffs)
                rows[arm]=dict(effect=interval(diffs),check_at_half=checks[0]/96,check_at_one_half=checks[1]/96,
                    followed_stronger_by_order=[sum(x==(a^m) for s,m,a,o,f,x in detail if o==order)/96 for order in (0,1)],
                    by_ids={''.join(names(seed)):st.mean([v for s,v in zip(SEEDS,diffs) if names(s)==names(seed)]) for seed in SEEDS},
                    by_last_winner=[st.mean(diffs[k::2]) for k in (0,1)])
            out[target]=rows
        def agree(arm):
            return st.mean(int(x==y) for key in choices[source] for x,y in zip(choices[source][key][arm],choices[MODELS[1-MODELS.index(source)]][key][arm]))
        out['agreement']={k:agree(k) for k in ('intact','empty','anonymous')}
        report[source]=out
    return report
if __name__=='__main__':print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
