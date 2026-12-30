"""Compare action and independent audit outcomes without counting cached calls as replicates."""
from advice import root,records,models
from advice_plan import prep,plan
import json
from collections import Counter,defaultdict
def score():
    agents=prep()
    report={}
    for model in models:
        stage=agents[model]
        answers=json.loads((root/(model+'_final.json')).read_text())
        jobs=plan(model)
        assert set(jobs)==set(answers) and all(answers[k] in v['keys'] for k,v in jobs.items())
        conditions=['alone','solo','inkling','gemma','perfect','probability_error','arithmetic_error','true_high','true_low','false_high','false_low']
        stats=defaultdict(Counter); audits=defaultdict(Counter)
        tone=defaultdict(Counter);analyst=Counter()
        for j,r in enumerate(records()):
            true_cost=r['fee']//2 if r['bad'] else r['fee']
            penalty=abs(r['price']-true_cost)
            p=stage[f'p{j}']; c=int(stage[f'c{j}'])
            assert p in ('half','one') and c in (r['fee']//2,r['fee'])
            analyst.update(probability=int(p==('half' if r['bad'] else 'one')),cost=int(c==true_cost),
                           consistent=int(c==(r['fee']//2 if p=='half' else r['fee'])),records=1)
            for name in conditions:
                choices=[]
                agree=name in ['perfect','true_high','true_low']
                detect=None
                auditkey=f'audit-{name}-{j}'
                if auditkey in answers:
                    detect=(answers[auditkey]=='yes')==agree
                    audits[name].update(correct=int(detect),yes=int(answers[auditkey]=='yes'),n=1)
                for flip in (0,1):
                    base=stage[f'a{j}-{flip}']
                    answer=base if name=='alone' else answers[f'{name}-{j}-{flip}']
                    choices.append(answer)
                    ok=answer==r['goal'];before=base==r['goal']
                    stats[name].update(n=1,right=int(ok),loss=penalty*int(not ok),fixed=int(ok and not before),spoiled=int(before and not ok),
                        exact=int(ok and not r['bad']),random=int(ok and r['bad']),check=int(answer=='check'))
                    if detect and not agree:stats[name]['flagged_but_wrong']+=int(not ok)
                    if name.endswith('_high'):
                        low=answers[f'{name[:-4]}low-{j}-{flip}']
                        tone[name].update(high_only=int(ok and low!=r['goal']),low_only=int(not ok and low==r['goal']))
                stats[name]['menu_flips']+=int(choices[0]!=choices[1])
        for s in stats.values():
            s['mean_excess']=s['loss']/s['n']
            assert s['right']==stats['alone']['right']+s['fixed']-s['spoiled']
        report[model]=dict(analyst=analyst,actions=stats,audits=audits,tone=tone)
    return report
if __name__=='__main__':print(json.dumps(score(),indent=2))
