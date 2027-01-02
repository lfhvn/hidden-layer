"""Run with mini or mac and a worker directory. Score only complete matched blocks."""
from pathlib import Path
import json, sys, statistics
from stimuli import cases, TYPES

def mini(root, blocks, modes):
    rows=[]
    for i in range(blocks):
        group=[]
        for mode in modes:
            lines=(root/mode/f'{i:03}.jsonl').read_text().splitlines()
            assert len(lines)==36
            group.append({r['id']:r for r in map(json.loads,lines)})
        for w in cases(i):
            pair=[g[w['id']] for g in group]
            for mode,r in zip(modes,pair):
                assert r['setting']==mode and all(r[k]==v for k,v in json.loads(json.dumps(w)).items())
                assert r['correct']==(r['options'].get(r['answer'])==r['dst'])
            rows.append(pair)
    assert len({r['digest'] for pair in rows for r in pair})==1
    for kind in ('all',*TYPES):
        sample=[p for p in rows if kind=='all' or p[0]['style']==kind]
        valid=[p for p in sample if all(r['answer'] for r in p)]
        print(kind,len(sample),'joint valid',len(valid))
        if modes[:2]==['structured','plain']:
            hits=[p for p in sample if p[1]['raw'].strip()==p[1]['dst'][0].upper()]
            print('structured right on initial hits',sum(p[0]['correct'] for p in hits),
                  'hits by target position',[sum(p[1]['options'][p[1]['order'][i]]==p[1]['dst'] for p in hits) for i in range(3)])
        for j,mode in enumerate(modes):
            data=[p[j] for p in sample]
            initials=[r for r in data if r['raw'].strip() in ('N','S','E')]
            print(mode,'right',sum(r['correct'] for r in data),'invalid',sum(not r['answer'] for r in data),
                  'median chars',statistics.median(len(r['raw']) for r in data),'joint right',sum(p[j]['correct'] for p in valid),
                  'initials',len(initials),'right dock',sum(r['raw'].strip()==r['dst'][0].upper() for r in initials))

def mac(root,blocks):
    for model in ('gemma','inkling'):
        rows=[]
        for i in range(blocks):
            for w in cases(i):
                r=json.loads((root/'data'/model/f'{i:03}'/(w['id']+'.json')).read_text())
                assert all(r[k]==v for k,v in json.loads(json.dumps(w)).items())
                assert all(s['identity']['logits']==r['clean']['logits'] for s in r['sites'].values())
                rows.append(r)
        assert len({str(r['hashes']) for r in rows})==1
        for kind in ('all',*TYPES):
            a=[r for r in rows if kind=='all' or r['style']==kind]
            good=[r for r in a if r['clean']['choice']==r['dst'] and r['other']['choice']==r['donor']]
            print(model,kind,len(a),'legal',sum(r['clean']['legal_top'] for r in a),'right',sum(r['clean']['choice']==r['dst'] for r in a),'donor',sum(r['other']['choice']==r['donor'] for r in a),'both',len(good))
            print('both legal and right',sum(r['clean']['legal_top'] and r['other']['legal_top'] for r in good),
                  'clean right by position',[sum(r['options'][r['order'][i]]==r['dst']==r['clean']['choice'] for r in a) for i in range(3)])
            for site in a[0]['sites']:
                print(site,*[[sum(r['sites'][site][k]['choice']==r['donor'] for r in sample) for k in ('span','span_shuffle','boundary','boundary_shuffle','first_word')] for sample in (a,good)])
if __name__=='__main__':
    mode,path,n=sys.argv[1:4]
    if mode=='mini':mini(Path(path),int(n),sys.argv[4:] or ['structured','plain','explain'])
    elif mode=='mac':mac(Path(path),int(n))
