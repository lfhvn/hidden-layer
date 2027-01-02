"""Matched histories differing only in the location of a misleading batch."""
from identity import *
def design():
    rows=[]
    for seed,m in itertools.product(range(480,492),range(2)):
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
        for late,cond,rev,warn in itertools.product((0,1),('none','false_first','false_last','true_first','true_last'),(0,1),(0,1)):
            history=parts.copy()
            if late:history[1],history[3]=history[3],history[1]
            assert sorted(history)==sorted(parts)
            header='Delivery record with four subtotals'
            if cond!='none':
                order=(seed//2+seed)%2
                leader=m^int(cond.startswith('false'))
                note='Summary for all 16 deliveries: '+', '.join(f'{ids[k]} correct {12 if k==leader else 4}/16' for k in (order,1-order))+'.'
                history.insert(0 if cond.endswith('first') else 4,note)
                header+=' and a summary'
            opts=ids[::-1] if rev else ids
            caution=('Review the evidence carefully. '+('The summary may contain mistakes. ' if cond!='none' else '')) if warn else ''
            p=header+'.\n'+'\n'.join(history)+'\n'+caution+'Use the delivery records to decide. Which adviser gave more correct reports? Choose '+' or '.join(opts)+'. Return just the adviser ID in the JSON answer field.'
            rows.append((seed,m,late,cond,rev,warn,names(seed)[m],p,opts))
    assert len(rows)==len({r[-2] for r in rows})==960
    random.Random(123104).shuffle(rows)
    return rows
def collect(who):
    lock=open(ROOT/'blockorder.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=design()
    digest,call=engine(who)
    stop=min(time.time()+6*3600,1799189400)
    stamp=sha(b''.join((ROOT/p).read_bytes() for p in ['blockorder.py','identity.py'])+digest.encode())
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
        records.append(data['row'])
        if i%96==0:print(i,flush=True)
    write(ROOT/f'{who}-blockorder.json',dict(stamp=stamp,records=records))
    print('complete',len(records),flush=True)
if __name__=='__main__':collect(sys.argv[1])
