"""Replay aggregate scoring from compact categorical choices without requiring inference."""
import json,sys
from pathlib import Path
import advice,advice_plan,advice_score,advice_display
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent
if __name__=='__main__':
    if '--pack' in sys.argv:
        records=advice.records()
        data={'records':records}
        for model in advice.models:
            for suffix in ('','_final','_display'):
                name=model+suffix
                out=json.loads((root/(name+'.json')).read_text())
                if suffix=='_final':keys=advice_plan.plan(model)
                elif suffix=='_display':keys=dict(advice_display.display_jobs())
                else:keys=dict(list(advice.first(records))+list(advice.second(records,out)))
                assert set(out)==set(keys)
                data[name]=''.join(str(r['keys'].index(out[k])) for k,r in keys.items())
        (root/'advice_choices.json').write_text(json.dumps(data,indent=2))
    data=json.loads((root/'advice_choices.json').read_text())
    with TemporaryDirectory() as folder:
        tmp=Path(folder)
        for module in (advice,advice_plan,advice_score,advice_display):module.root=tmp
        rows=data['records']
        (tmp/'records.json').write_text(json.dumps(rows))
        for suffix in ('','_final','_display'):
            for model in advice.models:
                name=model+suffix
                answers={}
                def expand(plan):
                    for k,r in plan:answers[k]=r['keys'][int(data[name][len(answers)])]
                if suffix=='_final':expand(advice_plan.plan(model).items())
                elif suffix=='_display':expand(advice_display.display_jobs())
                else:
                    expand(advice.first(rows))
                    expand(advice.second(rows,answers))
                assert len(answers)==len(data[name])
                (tmp/(name+'.json')).write_text(json.dumps(answers))
        for name,fn in [('advice_summary',advice_score.score),('advice_display_summary',advice_display.score)]:
            assert fn()==json.loads((root/(name+'.json')).read_text())
            print(name,'verified')
