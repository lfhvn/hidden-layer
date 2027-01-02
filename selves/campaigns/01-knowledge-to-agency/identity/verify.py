from identity import *
from identity_score import analyze
import tempfile
def test():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        for who in MODELS:
            histories={};results={}
            for seed in SEEDS:
                for m in (0,1):
                    h=[]
                    for row in schedule(seed,m):
                        h.append(update(row,2,h[-1][-1] if h else 200))
                    validate(seed,m,h)
                    assert h[15][-1]==168
                    key=f'{seed}-{m}'
                    histories[key]=h
                    results[key]={}
                    for arm in ARMS:
                        tasks=[prompt(seed,h[:16],probe,arm) for probe in PROBES]
                        forced=arm.startswith('forced')
                        assert len(set(p for p,_ in tasks))==(4 if forced else 8)
                        assert all(('Check costs' not in p and len(keys)==2) if forced else (len(keys)==3 and 'Check costs' in p) for p,keys in tasks)
                        results[key][arm]=[a if arm.endswith('empty') else a^m for a,_,_ in PROBES]
            stamp=dict(script='test')
            train=root/f'{who}-train.json'
            write(train,dict(stamp=stamp,histories=histories))
            for target in MODELS:
                write(root/f'{who}-to-{target}.json',dict(stamp=stamp,history_hash=sha(train.read_bytes()),results=results))
        r=analyze(root)
        for s in MODELS:
            assert r[s]['mean_training_cost_16']['actual']==16
            for target in MODELS:
                assert r[s][target]['intact']['effect']['mean']==1
                assert r[s][target]['empty']['effect']['mean']==0
                assert r[s][target]['forced']['effect']['mean']==1
if __name__=='__main__':test();print('design and scoring checks passed')
