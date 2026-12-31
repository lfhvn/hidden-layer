"""Counterbalance summary placement using fresh paired histories."""
import tally
from identity import *
def design():
    rows=[]
    tally.SEEDS2=list(range(300,312))
    for s,m,a,o,price,c,text,keys in tally.cases():
        if price!='forced' or c=='raw':continue
        head,tail=text.split('Earlier deliveries in chronological order:\n')
        log,rest=tail.split('Summary: ')
        counts,q=rest.split('\nNew round.')
        first=head+'Summary: '+counts+'\nEarlier deliveries in chronological order:\n'+log+'New round.'+q
        assert sorted(first.splitlines())==sorted(text.splitlines())
        for pos,p in [('first',first),('last',text)]:rows.append((s,m,a,o,c,pos,p,keys))
    assert len(rows)==len({r[-2] for r in rows})==384
    random.Random(123100).shuffle(rows)
    return rows
def collect(who):
    lock=open(ROOT/'placement.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    digest,call=engine(who)
    stop=min(time.time()+6*3600,1799189400)
    tasks=design()
    stamp=sha(b''.join((ROOT/p).read_bytes() for p in ['placement.py','tally.py','identity.py'])+digest.encode())
    records=[]
    for i,(*info,text,keys) in enumerate(tasks):
        path=ROOT/f'{i:03}.json'
        if time.time()>stop or (ROOT/'STOP').exists() or shutil.disk_usage(ROOT).free<8*1024**3:sys.exit(42)
        if not path.exists():
            ans,n,legal=call(text,keys)
            assert 0<n<4000 and ans in (0,1)
            write(path,dict(stamp=stamp,row=info+[ans,legal,n]))
        data=json.loads(path.read_text())
        assert data['stamp']==stamp and data['row'][:6]==info
        records.append(data['row'])
        if i%48==0:print(i,flush=True)
    write(ROOT/f'{who}-placement.json',dict(stamp=stamp,records=records))
    print('complete',len(records),flush=True)
if __name__=='__main__':collect(sys.argv[1])
