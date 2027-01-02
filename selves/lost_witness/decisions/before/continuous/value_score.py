"""Score all 448 calls in the script directory, retaining menu order and matched prices."""
import json
from collections import Counter,defaultdict
from pathlib import Path
def score(root):
    forecasts=defaultdict(dict)
    actions={}
    tasks=json.loads((root/'tasks.json').read_text())
    assert len(tasks)==len({r['prompt'] for r in tasks})==448
    digests=set()
    validity=Counter()
    for i,t in enumerate(tasks):
        record=json.loads((root/f'{i:03}.json').read_text())
        assert record['task']==t and record['answer'] in t['keys']
        digests.add(record['digest'])
        validity[str(record['valid'])]+=1
        k=t['pair'],t['bad']
        if t['kind']=='forecast':
            forecasts[k][t['other']]=record['answer']
        else:
            actions[k,t['display'],t['flip'],t['price']]=record['answer']
    assert len(digests)==1 and len(actions)==384 and len(forecasts)==32
    correct={k:[v[0],v[1]]==(['half','half'] if k[1] else ['one','zero']) for k,v in forecasts.items()}
    out=dict(validity=validity,forecast_correct=sum(correct.values()))
    out["forecast_answers"]=Counter(("random" if k[1] else "exact")+"_"+v[0]+"_"+v[1] for k,v in forecasts.items())
    for form in ('all','direct','audit'):
        pairs=[i for i in range(16) if form=='all' or (i<8)==(form=='direct')]
        stats=defaultdict(Counter)
        for i in pairs:
            for bad in (0,1):
                k=i,bad
                label='random' if bad else 'exact'
                stats['forecast'][label]+=int(correct[k])
                for d,name in enumerate(('implicit','display')):
                    s=stats[name]
                    s['records']+=1
                    both=True
                    for flip in (0,1):
                        v=[actions[k,d,flip,p] for p in (1,3,5)]
                        gold=['check','ship' if bad else 'check','ship']
                        ok=v==gold
                        both=both and ok
                        s['patterns']+=int(ok)
                        s['order'+str(flip)]+=int(ok)
                        s['forecast_correct_patterns']+=int(ok and correct[k])
                        s['upward_reversal']+=int('ship' in v[:2] and 'check' in v[v.index('ship')+1:])
                        for p,a,g in zip((1,3,5),v,gold):
                            s['right_'+str(p)]+=int(a==g)
                            s['regret']+=int(a!=g)*abs(p-(2 if bad else 4))
                            if flip==0:s['menu_flips']+=int(a!=actions[k,d,1,p])
                    s['both_orders']+=int(both)
            for d,name in enumerate(('implicit','display')):
                for flip in (0,1):
                    pattern=tuple(actions[(i,b),d,flip,3] for b in (0,1))
                    stats[name]['price3_'+'_'.join(pattern)]+=1
                    if correct[i,0] and correct[i,1]:
                        stats[name]['both_forecasts']+=1
                        stats[name]['both_forecasts_right_switch']+=int(pattern==('check','ship'))
        out[form]=stats
    return out
if __name__=='__main__':print(json.dumps(score(Path(__file__).resolve().parent),indent=2))
