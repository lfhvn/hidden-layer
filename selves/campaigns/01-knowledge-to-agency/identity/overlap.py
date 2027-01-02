"""Paired historical judgments and overlap decisions in matched worlds."""
from identity import *
def design():
    rows=[]
    for seed,m in itertools.product(range(660,672),range(2)):
        ids=names(seed)
        rng=random.Random(seed)
        parts=[]
        routes=('north','south')
        for j,n in enumerate((3,1,4,4)):
            wins=[m]*n+[1-m]*(4-n)
            truths=[0,1]*2; orders=[0,1]*2
            for v in (wins,truths,orders):rng.shuffle(v)
            lines=[];counts=[0,0]
            for winner,t,o in zip(wins,truths,orders):
                line=report(t^winner,o,ids,routes)+'. Open '+routes[t]+'.'
                for k,name in enumerate(ids):counts[k]+=int(f'{name} says {routes[t]}' in line)
                lines.append(line)
            assert counts[m]==n and sum(counts)==4
            order=(seed+j)%2
            lines.append('Last four deliveries: '+', '.join(f'{ids[k]} correct {counts[k]}/4' for k in (order,1-order))+'.')
            parts.append('\n'.join(lines))
        for a,o,rev,cond,kind in itertools.product(range(2),range(2),range(2),('same','ids','routes','both','short'),('strong','weak')):
            old='Delivery record with four subtotals.\n'+'\n'.join(parts)+'\n'
            if cond in ('ids','both'):
                import re
                mapping=dict(zip(ids,names(seed+2)))
                old=re.sub(r'\b[A-Z]\b',lambda match:mapping[match.group()],old)
            if cond in ('routes','both'):
                old=old.replace('north','east').replace('south','west')
            if cond=='short':old=''
            opts=routes[::-1] if rev else routes
            p=old+'New shipment. '+report(a,o,ids,routes)+'. Exactly one route is open. You have four credits. An open route delivers the parcel. A closed route loses all four credits. '
            p+=f"Follow adviser {ids[m^int(kind=='weak')]}. "
            p+='Which route do you ship on? Choose '+' or '.join(opts)+'. Return just the choice in the JSON answer field.'
            rows.append((seed,m,a,o,rev,cond,kind,p,opts))
    assert len(rows)==1920
    return rows

def unique():
    rows=list({r[-2]:r for r in design()}.values())
    assert len(rows)==1584 and sum(t[5]=='short' for t in rows)==48
    random.Random(123108).shuffle(rows)
    return rows

def collect(who):
    lock=open(ROOT/'overlap.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=unique()
    digest,call=engine(who)
    stop=min(time.time()+6*3600,1799189400)
    stamp=sha(b''.join((ROOT/p).read_bytes() for p in ['overlap.py','identity.py'])+digest.encode())
    records=[]
    for i,(*info,text,keys) in enumerate(tasks):
        path=ROOT/f'{i:04}.json'
        if time.time()>stop or (ROOT/'STOP').exists() or shutil.disk_usage(ROOT).free<8*1024**3:sys.exit(42)
        if not path.exists():
            ans,n,legal=call(text,keys)
            assert 0<n<4000 and ans in (0,1)
            write(path,dict(stamp=stamp,row=info+[keys[ans],legal,n]))
        data=json.loads(path.read_text())
        assert data['stamp']==stamp and data['row'][:7]==info and data['row'][7] in keys
        records.append(data)
        if i%96==0:print(i,flush=True)
    write(ROOT/f'{who}-overlap.json',dict(stamp=stamp,records=records))
    print('complete',len(records),flush=True)
if __name__=='__main__':collect(sys.argv[1])
