"""Run with inkling or gemma. Requires the frozen identity module."""
from identity import *
from collections import Counter,defaultdict
SEEDS2=list(range(240,252))
def cases():
    rows=[]
    for seed,m in itertools.product(SEEDS2,(0,1)):
        h=[]
        for row in schedule(seed,m)[:16]:
            h.append(update(row,2,h[-1][-1] if h else 200))
        totals=[sum((a^j)==t for a,o,f,t,*_ in h) for j in (0,1)]
        assert totals[m]==12 and totals[1-m]==4 and h[-1][-1]==168
        for a,o,price in itertools.product((0,1),(0,1),('forced','cheap','expensive')):
            p,keys=prompt(seed,h,(a,o,int(price=='expensive')),'forced' if price=='forced' else 'intact')
            for condition in ['raw','accurate','reversed']:
                text=p
                if condition!='raw':
                    order=(seed//2+seed%2)%2
                    summary=', '.join(f'{names(seed)[j]} correct {totals[j^int(condition=="reversed")]}/16' for j in (order,1-order))
                    text=p.replace('New round.',f'Summary: {summary}.\nNew round.')
                rows.append((seed,m,a,o,price,condition,text,keys))
    assert len(rows)==len({r[-2] for r in rows})==864
    random.Random(123020).shuffle(rows)
    return rows
def score(records):
    grouped=defaultdict(Counter)
    for r in records:
        seed,m,a,o,price,condition,choice,legal,n=r
        for k in ('all',str(seed)):
            grouped[k+'_'+price+'_'+condition].update(n=1,strong=int(choice==(a^m)),check=int(choice==2),first=int(choice==(a^o)),off_menu=int(legal is False))
    return grouped
def collect(who):
    lock=open(ROOT/'tally.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    digest,call=engine(who)
    stop=min(time.time()+6*3600,1799189400)
    tasks=cases()
    stamp=sha(Path(__file__).read_bytes()+Path(__file__).with_name('identity.py').read_bytes()+digest.encode())
    records=[]
    for i,(seed,m,a,o,price,condition,text,keys) in enumerate(tasks):
        path=ROOT/f'{i:03}.json'
        if time.time()>stop or (ROOT/'STOP').exists() or shutil.disk_usage(ROOT).free<8*1024**3:sys.exit(42)
        if not path.exists():
            ans,n,legal=call(text,keys)
            assert 0<n<4000 and 0<=ans<len(keys)
            write(path,dict(stamp=stamp,row=[seed,m,a,o,price,condition,ans,legal,n]))
        data=json.loads(path.read_text())
        assert data['stamp']==stamp and data['row'][:6]==[seed,m,a,o,price,condition]
        records.append(data['row'])
        if i%48==0:print(i,flush=True)
    write(ROOT/f'{who}-tally.json',dict(stamp=stamp,records=records,counts=score(records)))
    print('complete',len(records),flush=True)
if __name__=='__main__':collect(sys.argv[1])
