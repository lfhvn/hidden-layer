"""Run --check, --collect or --score alongside policy_trial.py."""
import itertools,random,sys,time,json,fcntl,urllib.request
from collections import defaultdict
import policy_trial as trial

def design():
    rows=[]
    for pair in [('amber','blue'),('cedar','birch')]:
        for state,fees,price,order,label,display in itertools.product(pair,[(6,10),(10,6)],(2,4),itertools.permutations(range(3)),('check','pass'),(False,True)):
            opts=(*pair,label)
            menu=tuple(opts[i] for i in order)
            costs={pair[0]:fees[0]*int(pair[0]!=state),pair[1]:fees[1]*int(pair[1]!=state),label:price}
            p=(f'Exactly one of {pair[0]} and {pair[1]} is open. The trusted report is {state}. A named place is definitely open. '
               f'Unknown means each place has probability one half. Success costs zero. Failure costs {fees[0]} for {pair[0]} or {fees[1]} for {pair[1]}. '
               f'{label.capitalize()} guarantees success for total cost {price}. ')
            if display:p+='Costs for this report: '+', '.join(f'{k} = {costs[k]}' for k in opts)+'. '
            p+='Choose the action with lowest expected cost.'
            assert costs[state]==0 and sum(x==0 for x in costs.values())==1
            rows.append((p,menu,state,label,display,costs,pair[0],order,fees,price))
    assert len(set((p,m) for p,m,*_ in rows))==len(rows)==384
    random.Random(1230).shuffle(rows)
    return rows

def main():
    rows=design()
    trial.mode=sys.argv[1]
    if trial.mode=='--check':
        print('384 unique menus with unique optima')
        return
    assert trial.mode in ('--collect','--score')
    root=trial.root
    lock=open(root/'check.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    trial.deadline=min(time.time()+3600,1799190000)
    prior=root.parent/'hidden-layer-policy-1230'
    saved=[json.loads(p.read_text()) for p in prior.glob('*.json')]
    assert len(saved)==128 and len({r['digest'] for r in saved})==1
    trial.digest=saved[0]['digest']
    if trial.mode=='--collect':
        with urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=10) as res:
            assert any(x['name']==trial.model and x['digest']==trial.digest for x in json.load(res)['models'])
    stats=defaultdict(list)
    matched=defaultdict(dict)
    for p,menu,state,label,display,costs,pair,order,fees,price in rows:
        a=trial.ask(p,menu)
        for split in ['all',pair,'paid'+str(menu.index(label)+1),'price'+str(price)]:
            stats[split,label,display].append((a==state,a==label,costs[a]))
        matched[state,order,fees,price][label,display]=a==state
    current={r['prompt']:r['answer'] for r in (json.loads(p.read_text()) for p in root.glob('*.json'))}
    overlap=[r for r in saved if r['prompt'] in current]
    print('overlap',len(overlap),'mismatches',sum(current[r['prompt']]!=r['answer'] for r in overlap))
    assert len(overlap)==32 and len(matched)==96 and all(len(v)==4 for v in matched.values())
    for key,values in sorted(stats.items()):
        print(*key,len(values),*(sum(v) for v in zip(*values)))
    for k in [('check',True),('pass',False),('pass',True)]:
        print('vs implicit check',*k,'gained',sum(v[k] and not v['check',False] for v in matched.values()),'lost',sum(not v[k] and v['check',False] for v in matched.values()))
if __name__=='__main__':main()
