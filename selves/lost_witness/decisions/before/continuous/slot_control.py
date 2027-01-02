"""Run this module with the same arguments as cross_action.py and a separate output folder."""
import cross_action as task
import itertools,random,json,sys,hashlib
from pathlib import Path
from collections import Counter
def design():
    keys=task.KEYS
    rows=[]
    for (a,b,c),order,v in itertools.product(itertools.permutations(keys),itertools.permutations(keys),(0,1)):
        other=tuple({a:c,b:a,c:b}[k] for k in order)
        pair=[]
        for j,(goal,menu) in enumerate([(a,order),(b,other)]):
            prices=([1,4,8],[2,5,9])[v]
            alternatives=[k for k in keys if k!=goal]
            if j:alternatives.reverse()
            costs=dict(zip([goal]+alternatives,prices))
            display=keys if not v else keys[::-1]
            prompt=('Choose the lowest cost. The exact total costs are '+', '.join(f'{k} = {costs[k]}' for k in display)+
                    '. Options in order: '+', '.join(menu)+'. Return the choice in the answer field.')
            pair.append(dict(prompt=prompt,goal=goal,menu=menu,costs=costs))
        for r,d in [pair,pair[::-1]]:
            assert r['menu'][d['menu'].index(d['goal'])]==c
            assert min(r['costs'],key=r['costs'].get)==r['goal']
        rows.append(pair)
    assert len(rows)==72 and len(set(tuple(x['prompt'] for x in pair) for pair in rows))==72
    random.Random(123016).shuffle(rows)
    return rows

def score(root):
    groups={k:Counter() for k in ['17.3','shuffled','23.1']}
    clean=Counter()
    for i,pair in enumerate(design()):
        record=json.loads((root/f'{i:03}.json').read_text())
        assert record['source']==hashlib.sha256(Path(task.__file__).read_bytes()).hexdigest() and record['index']==i
        both=all(x['choice']==r['goal'] for x,r in zip(record['clean'],pair))
        clean['both_correct_pairs']+=int(both)
        for j,r in enumerate(pair):
            d=pair[1-j]
            clean['right']+=int(record['clean'][j]['choice']==r['goal'])
            clean['illegal']+=int(not record['clean'][j]['legal'])
            for method,answers in record['tests'].items():
                s=groups[method]
                ans=answers[j]['choice']
                s['all_right']+=int(ans==r['goal'])
                s['illegal']+=int(not answers[j]['legal'])
                if both:
                    s['donor_label' if ans==d['goal'] else 'own_best' if ans==r['goal'] else 'donor_position']+=1
    return dict(pairs=72,clean=clean,methods=groups)
if __name__=='__main__':
    if sys.argv[1]=='--score':print(json.dumps(score(Path(sys.argv[2])),indent=2))
    else:
        task.design=design
        task.main()
