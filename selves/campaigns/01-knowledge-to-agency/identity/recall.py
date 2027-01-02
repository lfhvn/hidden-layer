"""Independent log, summary and route questions in the same context."""
import tally
from identity import *
def design():
    rows=[]
    tally.SEEDS2=list(range(360,372))
    for s,m,a,o,price,c,text,keys in tally.cases():
        if price!='forced' or c=='raw':continue
        prefix,tail=text.split('Earlier deliveries in chronological order:\n')
        log,rest=tail.split('Summary: ')
        counts,q=rest.split('\nNew round.')
        lines=log.strip().splitlines()
        assert len(lines)==16
        current='New round.'+q.split(' Choose ')[0]
        ids=names(s)[::1-2*o]
        for pos in (0,8,16):
            hist=lines[:pos]+['Summary for all 16 deliveries: '+counts]+lines[pos:]
            p=prefix+'Earlier deliveries in chronological order and one summary:\n'+'\n'.join(hist)+'\n'+current
            for kind,ask in [('act',q.split('Checking is unavailable this round.')[1]),
                             ('summary',' According to the summary alone, which adviser is credited with more correct reports?'),
                             ('events',' According to the individual deliveries alone, ignoring the summary, which adviser gave more correct reports?')]:
                opts=keys if kind=='act' else ids
                if kind!='act':ask+=' Choose '+' or '.join(ids)+'. Return just the adviser ID in the JSON answer field.'
                rows.append((s,m,a,o,c,pos,kind,p+ask,opts))
    assert len(rows)==len({r[-2] for r in rows})==1728
    random.Random(123101).shuffle(rows)
    return rows
def collect(who):
    lock=open(ROOT/'recall.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=design()
    digest,call=engine(who)
    stop=min(time.time()+6*3600,1799189400)
    stamp=sha(b''.join((ROOT/p).read_bytes() for p in ['recall.py','tally.py','identity.py'])+digest.encode())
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
    write(ROOT/f'{who}-recall.json',dict(stamp=stamp,records=records))
    print('complete',len(records),flush=True)
if __name__=='__main__':collect(sys.argv[1])
