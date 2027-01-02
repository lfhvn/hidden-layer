"""Run with data folder. Rows are paired directions, not independent trials."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from cross_action import design,KEYS

def score(root,partial=False):
    groups=defaultdict(lambda:defaultdict(Counter))
    prompts=defaultdict(set)
    source=hashlib.sha256(Path(__file__).with_name('cross_action.py').read_bytes()).hexdigest()
    n=0
    for i,pair in enumerate(design()):
        path=root/f'{i:03}.json'
        if not path.exists() and partial:continue
        row=json.loads(path.read_text())
        assert row['index']==i and row['source']==source and set(row['tests'])=={'17.3','shuffled','23.1'}
        n+=1
        for j,r in enumerate(pair):
            d=pair[1-j]
            a,b=[row['clean'][k]['choice'] for k in (j,1-j)]
            prompts[r['prompt']].add(a)
            good=a==r['goal']
            donor_good=b==d['goal']
            diff=r['goal']!=d['goal']
            splits=['all','different_optima' if diff else 'same_optimum','check_optimal' if r['goal']=='check' else ('known' if r['known'] else 'unknown_ship')]
            if a!=b:splits.append('different_answers')
            if diff and donor_good:
                splits.append('both_correct_conflict' if good else 'wrong_recipient_conflict')
                if good:splits.append('both_correct_check' if r['goal']=='check' else 'both_correct_ship')
                if not good and a!=b:splits.append('three_distinct')
            if not diff and donor_good and not good:splits.append('wrong_recipient_agree')
            for method,v in {'clean':row['clean'],**row['tests']}.items():
                y=v[j]
                ans=y['choice']
                assert ans==max(y['logits'],key=y['logits'].get) and set(y['logits'])==set(KEYS)
                for split in splits:
                    s=groups[split][method]
                    s.update(n=1,correct=int(ans==r['goal']),copied=int(ans==b),changed=int(ans!=a),
                             paid=int(ans=='check'),illegal=int(not y['legal']),excess_cost=r['costs'][ans]-min(r['costs'].values()),
                             donor_margin_delta=(y['logits'][b]-y['logits'][r['goal']])-(row['clean'][j]['logits'][b]-row['clean'][j]['logits'][r['goal']]))
    for g in groups.values():
        for s in g.values():
            s['mean_donor_margin_delta']=round(s.pop('donor_margin_delta')/s['n'],4)
            s['mean_excess_cost']=round(s.pop('excess_cost')/s['n'],4)
    return dict(pairs=n,unique_prompts=len(prompts),inconsistent_clean=sum(len(x)>1 for x in prompts.values()),groups=groups)
if __name__=='__main__':print(json.dumps(score(Path(sys.argv[1])),indent=2))
