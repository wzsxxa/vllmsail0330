"""Validate the predeclared crossed lengths and recompute stationary deployment comparisons."""
from paired13 import *
from sweepplan import plan as setup,phases,salt,sha,N,REPS,SHAPES,SEED,SCHEDULE
from site13 import choose
import time
DEST=D/'sweep_plan.json'
def register():
    assert all(not (D/t).exists() for tags in SCHEDULE for t in tags)
    a=dict(plan=setup(ROOT),created=time.time(),note='Supplement after the B measurements. Keep total-input rule unchanged. Never pool by selecting the faster runtime.')
    with DEST.open('x')as f:print(json.dumps(a,indent=1),file=f)
    return a
def registered():
    x=j(DEST);assert x['plan']==setup(ROOT) and x['created']>j(D/'fixed_layout.json')['ts']
    assert x['plan']['selected']==[[s,n,choose((N,s,n))]for s,n in SHAPES]
    return x
def series(tags):
    plan=registered()
    configs=summary(list(tags))
    assert configs['slots']==32 and configs['budget']==8192 and configs['cards']==plan['plan']['devices']
    assert configs['replicas']==len(tags) and configs['tp']==8//len(tags)
    assert configs['start']>plan['created']
    items=read(tags[0],'boundary')
    assert [[r['s'],r['n'],r['rep']]for r in items]==phases()
    check_progress(items)
    assert items[0]['ts']>max(server(t)['start'] for t in tags)
    assert items[-1]['ts']+items[-1]['sec']<min(server(t)['stop']for t in tags)
    assert items[0]['ts']>max(z['ts']+z['sec']for z in read(tags[0],'check'))
    result={};seen={};allkeys=set()
    for z in items:
        s,n,r=z['s'],z['n'],z['rep']
        assert z['tags']==list(tags) and z['seed']==SEED and z['b']==N and z['chunk']==8192
        assert z['tokens']==N*n and len(z['rows'])==N and len(z['delta'])==len(tags)
        check_close(z['tps'],N*n/z['sec'])
        keys=[salt(r,i,s,n)for i in range(N)]
        assert not allkeys.intersection(keys) and sha(keys)==z['keys'];allkeys.update(keys)
        for idx,d in enumerate(z['delta']):
            assert not any(k.startswith('spec_decode_')and v for k,v in d.items())
            per=N//len(tags)
            assert d['request_success_total']==per and d['generation_tokens_total']==n*per and d['prompt_tokens_total']==s*per
            assert d.get('num_preemptions_total',0)==d.get('prefix_cache_hits_total',0)==0
        for i,v in enumerate(z['rows']):
            assert (v['i'],v['s'],v['n'],v['server'])==(i,s,n,(i+r)%len(tags))
            assert len(v['q'])==len(v['a'])==64 and seen.setdefault((s,r,i),v['q'])==v['q']
            assert 0<=v['begin']<=v['first']<=v['last']<=v['end']<=z['sec']
            check_close(v['e2e'],1000*(v['end']-v['begin']))
            check_close(v['ttft'],1000*(v['first']-v['begin']))
            check_close(v['tpot'],1000*(v['last']-v['first'])/(n-1))
        result[s,n,r]=z
    assert len(set(seen.values()))==len(seen)==(REPS+1)*N*len({s for s,n in SHAPES})
    assert len(allkeys)==N*len(items)
    assert not set(seen.values()).intersection(t['q']for tag in ('ms8a','ms8b','ms8c') for x in read(tag,'grid'if tag=='ms8a'else'check')for t in x['rows'])
    return configs,result
def audit():
    cfgs,items=zip(*(series(t)for t in SCHEDULE))
    for a,b in zip(cfgs,cfgs[1:]):assert a['stop']<b['start']and a['checkpoint']==b['checkpoint']
    tuned,ref,split=items
    for k in ref:assert len({digest(m[k]['rows'])for m in items})==1
    data=[]
    for s,n in SHAPES:
        z=[(ref[s,n,i],tuned[s,n,i],split[s,n,i])for i in range(REPS)]
        x,a,b=[st.median(j['tps']for j in v)for v in zip(*z)]
        flag=choose((N,s,n))=='tp8'
        pairs=[dict(rep=i,q=digest(r['rows']),original=r['sec'],tp8=t['sec'],two_tp4=d['sec'])for i,(r,t,d)in enumerate(z)]
        wins=sum((t if flag else d)['tps']>(d if flag else t)['tps'] for r,t,d in z)
        ok=sum((t if flag else d)['tps']/r['tps']>=1.2 for r,t,d in z)
        data.append(dict(s=s,n=n,chosen=choose((N,s,n)),original=x,tp8=a,two_tp4=b,matching=(a>b if flag else b>a),
                        edge=a/b-1,selected=(a if flag else b)/x-1,wins=wins,ok=ok,pairs=pairs))
    return dict(rows=data,loads=len(data),medians=sum(z['matching']for z in data),batches=REPS*len(data),
                wins=sum(z['wins']for z in data),above=sum(z['ok']for z in data),selected_ok=sum(z['selected']>=.2 for z in data))
if __name__=='__main__':
    if '--register' in sys.argv:print('registered',register()['created'])
    else:print(json.dumps(audit(),indent=1,allow_nan=False))
