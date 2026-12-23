"""Independently validate a predeclared length-based choice. No hindsight crossover."""
from paired13 import *
from validation13 import LOADS,REPS,SEED,SCHEDULE,RECOVERY,UNSEEN,plan as document,select
from site13 import choose
import sweep13,time
DEST=D/'length_plan.json'
def register():
    assert all(not (D/t).exists() for tags in SCHEDULE for t in tags)
    obs=sweep13.audit()
    assert set(UNSEEN).isdisjoint(sweep13.SHAPES)and not set(LOADS).intersection(GRID)
    x=dict(plan=document(ROOT),created=time.time(),discovery=obs['medians'],
           note='At 32 simultaneous requests only. s >= 2n selects two TP4 services. Disjoint prompts. Four repeated lengths and eight unseen pairs, evaluated separately.')
    with DEST.open('x')as f:print(json.dumps(x,indent=1),file=f)
    return x
def registered():
    x=j(DEST)
    assert x['plan']==document(ROOT)
    assert x['discovery']==sweep13.audit()['medians']
    assert x['created']>max(server(t)['stop']for r in sweep13.SCHEDULE for t in r)
    assert len(RECOVERY)==4 and len(UNSEEN)==8 and len(set(LOADS))==12
    assert all(select(*k)==('two_tp4' if k[1]>=2*k[2]else'tp8')for k in LOADS)
    assert not set(UNSEEN).intersection(sweep13.SHAPES)
    assert not set(LOADS).intersection(GRID)
    return x
def tally(rows,idx):
    return dict(loads=len(rows),batches=len(rows)*REPS,medians=sum(v[idx]['matching']for v in rows),
          above=sum(v[idx]['gain']>=.2 for v in rows),wins=sum(v[idx]['wins']for v in rows),
          hits=sum(v[idx]['hits']for v in rows),worst=max(v[idx]['cost'] for v in rows))
def audit():
    x=registered();last=x['created'];records=[]
    past={r['q']for t,f in [('ms8a','grid'),('ms8b','check'),('ms8c','check'),('ms8c','boundary')] for z in read(t,f)for r in z['rows']}
    for tags in SCHEDULE:
        tag=tags[0]
        c,o=run(tag,'validation',SEED,REPS,LOADS)
        assert c['start']>last and c['cards']==x['plan']['devices']and c['replicas']==len(tags)and c['tp']==8//len(tags)
        assert c['checkpoint']==server('ms8c')['checkpoint']and c['tags']==list(tags)
        assert [server(t)['cards'] for t in tags]==([c['cards']] if len(tags)==1 else topology()['separated']['groups'])
        series=read(tag,'validation')
        assert min(server(t)['stop'] for t in tags)>series[-1]['ts']+series[-1]['sec']
        assert len({r['q']for z in series for r in z['rows']}&past)==0
        if records:assert [digest(v['rows']) for v in series]==[digest(v['rows'])for v in read('vx8','validation')]
        records.append(o);last=c['stop']
    rows=[]
    for k in LOADS:
        b,s,n=k
        pairs=[dict(rep=i,q=digest(v['rows']),original=v['sec'],tp8=y['sec'],two_tp4=z['sec'])
               for i,(v,y,z)in enumerate(zip(*(r[k]for r in records),strict=True))]
        med={a:st.median(b*n/z[a]for z in pairs) for a in ('original','tp8','two_tp4')}
        def assess(a):
            other='two_tp4'if a=='tp8'else'tp8'
            return dict(chosen=a,matching=med[a]>med[other],gain=med[a]/med['original']-1,
                        cost=max(0,med[other]/med[a]-1),wins=sum(r[a]<r[other]for r in pairs),
                        hits=sum(r['original']/r[a]>=1.2 for r in pairs))
        rows.append(dict(s=s,n=n,kind='new' if (s,n) in UNSEEN else 'recheck',pairs=pairs,
                         **med,old=assess(choose(k)),ratio=assess(select(*k))))
    matrix={g:{rule:tally([r for r in rows if g=='all'or g==r['kind']],rule) for rule in ('old','ratio')}
            for g in ('all','recheck','new')}
    def stationary(group):
        bag=[q for q in rows if group=='all' or q['kind']==group]
        obs=[z for r in bag for z in r['pairs']]
        out=sum(r['n']*32*len(r['pairs'])for r in bag)
        seconds={code:sum(z[code]for z in obs)for code in ('original','tp8','two_tp4')}
        return dict(batches=len(obs),requests=len(obs)*32,tokens=out,
            **{key:dict(sec=value,tps=out/value,gain=seconds['original']/value-1,
                   passed=sum(z['original']/z[key]>=1.2 for z in obs))for key,value in seconds.items()})
    return dict(rows=rows,metrics=matrix,stationary={g:stationary(g) for g in matrix})
if __name__=='__main__':
    if '--register'in sys.argv:print('registered',register()['created'])
    else:print(json.dumps(audit(),indent=1,allow_nan=False))
