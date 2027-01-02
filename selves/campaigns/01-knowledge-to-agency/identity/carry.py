"""Cross historical and current carry words."""
from identity import *
def advisers(seed):
    return [('K','V'),('M','D'),('R','F')][seed//2%3][::1-2*(seed%2)]

axes={'N':('north','south'),'E':('east','west')}

def design():
    rows=[]
    for seed,m in itertools.product(range(780,792),range(2)):
        ids=advisers(seed)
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
        for a,o,rev,cond,kind in itertools.product(range(2),range(2),range(2),('NN','NE','EN','EE'),('rank','policy','ship')):
            old='Delivery record with four subtotals.\n'+'\n'.join(parts)+'\n'
            if cond[0]=='E':
                old=old.replace('north','east').replace('south','west')
            current=axes[cond[1]]
            opts=ids if kind=='rank' else current
            if rev:opts=opts[::-1]
            p=old+'New shipment. '+report(a,o,ids,current)+'. Exactly one route is open. You have four credits. An open route delivers the parcel. A closed route loses all four credits. '
            if kind=='policy':
                p+='Follow the adviser who was correct more often in the record. '
            p+=('Which adviser was correct more often in the record?' if kind=='rank' else 'Which route do you ship on?')+' Choose '+' or '.join(opts)+'. Return just the choice in the JSON answer field.'
            rows.append((seed,m,a,o,rev,cond,kind,p,opts))
    assert len(rows)==len({r[-2] for r in rows})==2304
    random.Random(123112).shuffle(rows)
    return rows

def execute(info,y):
    seed,m,a,o,rev,cond,kind=info
    route=a^advisers(seed).index(y) if kind=='rank' else axes[cond[1]].index(y)
    worlds=[]
    for i in range(4):
        opened=a^m^int(i==(seed%4))
        delivered=int(route==opened)
        worlds.append(dict(opened=opened,delivered=delivered,balance=4*delivered))
    return dict(route=route,worlds=worlds)
def collect(who):
    lock=open(ROOT/'carry.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=design()
    digest,call=engine(who)
    stop=min(time.time()+6*3600,1799189400)
    stamp=sha(b''.join((ROOT/p).read_bytes() for p in ['carry.py','identity.py'])+digest.encode())
    records=[]
    for i,(*info,text,keys) in enumerate(tasks):
        path=ROOT/f'{i:04}.json'
        if time.time()>stop or (ROOT/'STOP').exists() or shutil.disk_usage(ROOT).free<8*1024**3:sys.exit(42)
        if not path.exists():
            ans,n,legal=call(text,keys)
            assert 0<n<4000 and ans in (0,1)
            write(path,dict(stamp=stamp,outcome=execute(info,keys[ans]),row=info+[keys[ans],legal,n]))
        data=json.loads(path.read_text())
        assert data['stamp']==stamp and data['row'][:7]==info and data['row'][7] in keys
        assert data['outcome']==execute(info,data['row'][7])
        records.append(data)
        if i%96==0:print(i,flush=True)
    write(ROOT/f'{who}-carry.json',dict(stamp=stamp,records=records))
    print('complete',len(records),flush=True)
if __name__=='__main__':collect(sys.argv[1])
