"""Declare a deployment rule before the eight-card replications. Never pool two layouts as a service."""
from paired13 import *
import time
RULE=D/'fixed_layout.json'
SOURCES=('ms8a','ms8k','ms44a')
TESTS={'B':('repeat8','B'),'C':('confirm8','C')}
CAP=8192
def choose(load):
    b,s,n=load
    return 'two_tp4' if b*s>=2*CAP else 'tp8'
def register():
    for tag in ('ms44b','ms8b','ms8kb','ms8c','ms8kc','ms44c'):
        assert not (D/tag).exists(),tag
    raw={}
    for t in SOURCES:
        r=read(t,'grid')
        assert len(r)==78
        assert [(z['b'],z['s'],z['n'],z['rep'])for z in r]==[(*k,i)for k in GRID for i in range(-1,5)]
        raw[t]=hashlib.sha256((D/t/'grid.jsonl').read_bytes()).hexdigest()
    assert len({tuple(digest(z['rows'])for z in read(t,'grid'))for t in SOURCES})==1
    x=dict(ts=time.time(),cards=list(range(4,12)),design='A',hashes=raw,valid_on=['B','C'],budget=CAP,multiplier=2,
           note='Compare stationary workload classes only. No live switches and no best-of aggregation.',
           assignments=[[*q,choose(q)]for q in CHECK])
    with RULE.open('x')as f:print(json.dumps(x,indent=1),file=f)
    return x
def audit():
    a=j(RULE)
    assert a['budget']==CAP and a['multiplier']==2 and a['assignments']==[[*k,choose(k)]for k in CHECK]
    assert a['valid_on']==list(TESTS) and a['design']=='A' and a['cards']==list(range(4,12))
    for t in SOURCES:
        assert a['hashes'][t]==hashlib.sha256((D/t/'grid.jsonl').read_bytes()).hexdigest()
        assert max(z['ts']+z['sec']for z in read(t,'grid'))<=a['ts']
    for t in ('ms44b','ms8b','ms8kb','ms8c','ms8kc','ms44c'):
        assert server(t)['start']>a['ts']
    data=[]
    for key in CHECK:
        for trial,ids in TESTS.items():
            u,v=[paired(name)[2][key]for name in ids]
            assert u['x']==v['x'] and all(m['q']==p['q']and m['times'][0]==p['times'][0]for m,p in zip(u['pairs'],v['pairs'],strict=True))
            layout=choose(key)
            x,y=(u,v)if layout=='tp8'else(v,u)
            data.append(dict(load=list(key),name=trial,choice=layout,original=x['x']['tps'],tp8=u['y']['tps'],split=v['y']['tps'],
                quicker=x['y']['tps']>y['y']['tps'],matched=sum(a['tps'][1]>b['tps'][1] for a,b in zip(x['pairs'],y['pairs'],strict=True)),
                above=x['pass_n'],gain=x['gain']))
    details={}
    for desc in ('tp8','two_tp4'):
        keys=[z for z in CHECK if choose(z)==desc]
        details[desc]=dict(reference=total(['repeat8','confirm8'],keys),replicas=total(['B','C'],keys))
    return dict(groups=data,by_load=details)
if __name__=='__main__':
    if '--register'in sys.argv:print(register())
    else:print(json.dumps(audit(),indent=2))
