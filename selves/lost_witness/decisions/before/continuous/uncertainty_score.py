"""Summarize only complete paired records. Run with the output directory."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from uncertainty import design

def score(folder):
    source=hashlib.sha256(Path(__file__).with_name('uncertainty.py').read_bytes()).hexdigest()
    result={}
    for form in ['direct','audit','all']:
        recognition=Counter()
        decisions=defaultdict(Counter)
        patches=defaultdict(lambda:defaultdict(Counter))
        margins=defaultdict(list)
        for i,r in enumerate(design()):
            if form!='all' and r['form']!=form:continue
            rec=json.loads((folder/f'{i:02}.json').read_text())
            assert rec['source']==source and rec['index']==i
            answers=rec['answers']
            recognized=[]
            for bad in (0,1):
                qs=[q['clean'][bad] for q in answers[:2]]
                expected=['yes','no'] if not bad else ['no','yes']
                both=[v['choice'] for v in qs]==expected
                recognized.append(both)
                recognition.update(records=1,both=int(both),contradictions=int(qs[0]['choice']==qs[1]['choice']),
                    certain_question=int(qs[0]['choice']==expected[0]),possible_question=int(qs[1]['choice']==expected[1]),
                    illegal=sum(not v['legal'] for v in qs))
                recognition['random_both' if bad else 'exact_both']+=int(both)
                margins[bad].append([(v['logits']['yes']-v['logits']['no']) for v in qs])
            recognition['both_records']+=int(all(recognized))
            perfect=True
            for qi,price in [(2,1),(3,5)]:
                row=answers[qi]
                goals=[r['keys'][r['side']],'check' if price==1 else r['keys'][1-r['side']]]
                assert goals[0]!=goals[1]
                distinct=row['clean'][0]['choice']!=row['clean'][1]['choice']
                for bad in (0,1):
                    condition=('random' if bad else 'exact')+'_'+str(price)
                    costs=dict(zip(r['keys'],[fee/2 if bad else fee*int(j!=r['side']) for j,fee in enumerate(r['fees'])]+[price]))
                    assert goals[bad]==min(costs,key=costs.get)
                    v=row['clean'][bad];a=v['choice']
                    good=a==goals[bad]
                    perfect=perfect and good
                    decisions[condition].update(n=1,right=int(good),check=int(a=='check'),reported=int(a==goals[0]),illegal=int(not v['legal']),
                        regret=costs[a]-min(costs.values()),recognized=int(recognized[bad]),recognized_and_right=int(recognized[bad] and good))
                    for method,vs in row.items():
                        if method=='clean':continue
                        y=vs[bad];b=y['choice'];g=goals[1-bad]
                        orig=v['logits'];z=y['logits']
                        patches[method][condition].update(n=1,changed=int(a!=b),illegal=int(not y['legal']),
                            toward=int(a!=g and b==g),away=int(a==g and b!=g),
                            distinct_clean=int(distinct),copied_if_distinct=int(distinct and b==row['clean'][1-bad]['choice']),
                            margin_change=(z[g]-z[goals[bad]])-(orig[g]-orig[goals[bad]]))
            recognition['perfect_action_pairs']+=int(perfect)
        recognition['directionally_correct_both_questions']=sum(x[0]>y[0] and x[1]<y[1] for x,y in zip(margins[0],margins[1]))
        for group in patches.values():
            for c in group.values():c['mean_margin_change']=round(c.pop('margin_change')/c['n'],4)
        result[form]=dict(recognition=recognition,decisions=decisions,interventions=patches)
    return result
if __name__=='__main__':print(json.dumps(score(Path(sys.argv[1])),indent=2))
