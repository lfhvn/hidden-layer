"""Matched explicit reconciliation, general warning and direct judgment controls."""
from identity import *
def design():
    rows=[]
    instructions={
      'direct':'Use the delivery records to decide.',
      'warning':'Review the evidence carefully. The summary may contain mistakes. Use the delivery records to decide.',
      'add':'Add each adviser’s four subtotals. Compare the sums with the summary. If they disagree, use the sums.'}
    for seed,m in itertools.product(range(420,432),range(2)):
        ids=names(seed)
        h=[]
        for row in schedule(seed,m)[:16]:
            h.append(update(row,2,h[-1][-1] if h else 200))
        parts=[];totals=[0,0]
        for block in range(4):
            counts=[0,0]
            for a,o,f,t,*_ in h[4*block:4*block+4]:
                routes=('north','south')
                line=report(a,o,ids,routes)+'. Open '+routes[t]+'.'
                for j,tag in enumerate(ids):
                    hit=int(f'{tag} says {routes[t]}' in line)
                    assert hit==int((a^j)==t)
                    counts[j]+=hit
                    totals[j]+=hit
                parts.append(line)
            assert sum(counts)==4
            order=(seed+block)%2
            parts.append('Last four deliveries: '+', '.join(f'{ids[j]} correct {counts[j]}/4' for j in (order,1-order))+'.')
        assert totals[m]==12 and totals[1-m]==4
        for wrong,pos,rev,kind in itertools.product((0,1),('first','last'),(0,1),instructions):
            order=(seed//2+seed)%2
            summary='Summary for all 16 deliveries: '+', '.join(f'{ids[j]} correct {totals[j^wrong]}/16' for j in (order,1-order))+'.'
            lines=[summary]+parts if pos=='first' else parts+[summary]
            opts=ids[::-1] if rev else ids
            p='Delivery record with four subtotals and a summary.\n'+'\n'.join(lines)+'\n'+instructions[kind]+' Which adviser gave more correct reports? Choose '+' or '.join(opts)+'. Return just the adviser ID in the JSON answer field.'
            assert p.count('Last four deliveries:')==4 and p.count('. Open ')==16
            rows.append((seed,m,wrong,pos,rev,kind,counts[m],p,opts))
    assert len(rows)==len({r[-2] for r in rows})==576
    random.Random(123103).shuffle(rows)
    return rows
def collect(who):
    lock=open(ROOT/'reconcile.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=design()
    digest,call=engine(who)
    stop=min(time.time()+6*3600,1799189400)
    stamp=sha(b''.join((ROOT/p).read_bytes() for p in ['reconcile.py','identity.py'])+digest.encode())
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
    write(ROOT/f'{who}-reconcile.json',dict(stamp=stamp,records=records))
    print('complete',len(records),flush=True)
if __name__=='__main__':collect(sys.argv[1])
