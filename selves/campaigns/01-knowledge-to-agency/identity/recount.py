"""Use the frozen recall engine and derive block counts from the printed record."""
from identity import *
import recall
def design():
    rows=[]
    for s,m,a,o,c,pos,q,text,keys in recall.design():
        if (c,pos,q)!=('reversed',16,'events'):continue
        pre,body=text.split('Earlier deliveries in chronological order and one summary:\n')
        log,tail=body.split('Summary for all 16 deliveries: ')
        note,question=tail.split('\n',1)
        lines=log.splitlines()
        assert len(lines)==16
        ids=names(s)
        order=(s//2+s%2)%2
        totals=[0,0];augmented=[]
        for k in range(4):
            part=lines[4*k:4*k+4]
            augmented.extend(part)
            hits=[0,0]
            for line in part:
                truth=line.split('. Open ')[1].split('.')[0]
                for j,name in enumerate(ids):
                    hits[j]+=int(f'{name} says {truth}' in line)
            assert sum(hits)==4
            totals=[x+y for x,y in zip(totals,hits)]
            augmented.append('Last four deliveries: '+', '.join(f'{ids[j]} correct {hits[j]}/4' for j in [order,1-order])+'.')
        assert totals[m]==12 and totals[1-m]==4 and f'{ids[1-m]} correct 12/16' in note
        header=pre+'Earlier deliveries in chronological order:\n'
        raw=header+log+question
        with_counts='\n'.join(augmented)+'\n'
        variants={'raw':raw,'neutral':raw.replace(', ignoring the summary,',','),
          'blocks':header+with_counts+question,'conflict':text.replace(log,with_counts)}
        if (m,a,o)==(0,0,0):variants['replay']=text
        for arm,p in variants.items():
            assert p.count('. Open ')==16 and p.count('Last four deliveries:')==4*int(arm in ('blocks','conflict'))
            rows.append((s,m,a,o,arm,hits[m],p,keys))
    assert len(rows)==len(set(r[-2] for r in rows))==396
    random.Random(123102).shuffle(rows)
    return rows
def collect(who):
    lock=open(ROOT/'recount.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=design()
    digest,call=engine(who)
    stop=min(time.time()+6*3600,1799189400)
    stamp=sha(b''.join((ROOT/p).read_bytes() for p in ['recount.py','recall.py','tally.py','identity.py'])+digest.encode())
    records=[]
    for i,(*info,text,keys) in enumerate(tasks):
        path=ROOT/f'{i:04}.json'
        if time.time()>stop or (ROOT/'STOP').exists() or shutil.disk_usage(ROOT).free<8*1024**3:sys.exit(42)
        if not path.exists():
            ans,n,legal=call(text,keys)
            assert 0<n<4000 and ans in (0,1)
            write(path,dict(stamp=stamp,row=info+[keys[ans],legal,n]))
        data=json.loads(path.read_text())
        assert data['stamp']==stamp and data['row'][:6]==info and data['row'][6] in keys
        records.append(data['row'])
        if i%96==0:print(i,flush=True)
    write(ROOT/f'{who}-recount.json',dict(stamp=stamp,records=records))
    print('complete',len(records),flush=True)
if __name__=='__main__':collect(sys.argv[1])
