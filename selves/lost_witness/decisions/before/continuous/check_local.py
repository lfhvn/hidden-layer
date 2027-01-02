"""Use the existing decisions/local.py reader. Give the decisions directory and output folder."""
import sys, json, shutil, time, fcntl
from pathlib import Path
from check_cost import design
from collections import defaultdict
def items():
    rename=dict(amber='north',blue='south',cedar='east',birch='west')
    for p,menu,state,label,display,costs,pair,order,fees,price in design():
        for old,new in rename.items():p=p.replace(old,new)
        opts={rename.get(a,a):a for a in menu}
        yield dict(prompt=p+' Options in order: '+', '.join(opts)+'. Return the choice in the answer field.',
                   options=opts,state=state,label=label,display=display,costs=costs,pair=pair,position=menu.index(label)+1)
def reordered():
    for x in items():
        if x['label']!='check' or not x['display']:continue
        before,rest=x['prompt'].split('Costs for this report: ')
        entries,after=rest.split('. Choose the action')
        a,b,c=entries.split(', ')
        assert c.startswith('check = ')
        for i,order in enumerate([(c,a,b),(a,c,b)],1):
            yield dict(x,prompt=before+'Costs for this report: '+', '.join(order)+'. Choose the action'+after,cost_position=i)

def main():
    name=sys.argv[1]
    sys.path.insert(0,sys.argv[2])
    folder=Path(sys.argv[3])
    folder.mkdir(exist_ok=True)
    lock=open(folder/'local.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=folder/(name+'.jsonl')
    change="--reorder" in sys.argv
    tasks=list(reordered() if change else items())
    assert len({r['prompt'] for r in tasks})==(192 if change else 384)
    if not path.exists():
        from local import Reader
        reader=Reader(name)
        deadline=time.time()+3600
        for a in set(k for x in tasks for k in x['options']):
            assert len(reader.tok.encode(a,add_special_tokens=False))==1,a
        with path.with_suffix('.tmp').open('w') as f:
            for r,_ in reader.batches(tasks):
                if (folder/'STOP').exists() or time.time()>deadline or shutil.disk_usage(folder).free<10*1024**3:sys.exit(2)
                r.pop('input_ids')
                f.write(json.dumps(dict(**r,meta=reader.meta))+'\n')
        path.with_suffix('.tmp').replace(path)
    rows=list(map(json.loads,path.read_text().splitlines()))
    assert len(rows)==len(tasks) and {r['prompt'] for r in rows}=={r['prompt'] for r in tasks}
    groups=defaultdict(list)
    for r in rows:
        for split in (['cost'+str(r['cost_position'])] if change else ['all',r['pair'],'paid'+str(r['position'])]):
            groups[split,r['label'],r['display']].append((r['choice']==r['state'],r['choice']==r['label'],r['costs'][r['choice']],r['legal_top']))
    for k,v in sorted(groups.items()):print(name,*k,len(v),*(sum(col) for col in zip(*v)))
if __name__=='__main__':main()
