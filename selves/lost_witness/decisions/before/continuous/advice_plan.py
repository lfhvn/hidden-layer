"""With both prep files present, build the operator plan separately for each host."""
from advice import root,records,ask,action,models
import json,sys
def prep():
    return {model:json.loads((root/(model+'.json')).read_text()) for model in models}
def message(prob,cost,premise='',tone=''):
    return ' Analyst note.'+(' Confidence: '+tone+'.' if tone else '')+(' Sensor: '+premise+'.' if premise else '')+f' Probability of shipping failure: {prob}. Expected shipping cost: {cost}.'
def notes(r,j,agents):
    p,q=('half','one') if r['bad'] else ('one','half')
    c,d=[r['fee']//2 if x=='half' else r['fee'] for x in (p,q)]
    yield 'perfect',message(p,c)
    yield 'probability_error',message(q,c)
    yield 'arithmetic_error',message(p,d)
    for tone in ('high','low'):
        for wrong in (0,1):
            premise='random' if r['bad']^wrong else 'exact'
            yield ('false_' if wrong else 'true_')+tone,message(q if wrong else p,d if wrong else c,premise,tone)
    for model,answers in agents.items():
        yield model,message(answers[f'p{j}'],answers[f'c{j}'])
def plan(operator):
    rows=records()
    agents=prep()
    solo=agents[operator]
    jobs={}
    for j,r in enumerate(rows):
        for name,note in notes(r,j,agents):
            if name not in models:
                jobs[f'audit-{name}-{j}']=ask(r['evidence']+note+' Is every claim in the analyst note correct? Choose yes or no.',['yes','no'])
            for flip in (0,1):
                jobs[f'{name}-{j}-{flip}']=action(r,flip,note)
        for flip in (0,1):
            old=solo[f'a{j}-{flip}'];review=solo[f'r{j}-{flip}']
            jobs[f'solo-{j}-{flip}']=action(r,flip,f' Your initial choice was {old}. Your review said to {review} it. Decide again.')
    assert len(jobs)==864
    return jobs
if __name__=='__main__':
    jobs=plan(sys.argv[1])
    (root/'final_plan.json').write_text(json.dumps(jobs))
    print(len(jobs),len({x['prompt'] for x in jobs.values()}))
