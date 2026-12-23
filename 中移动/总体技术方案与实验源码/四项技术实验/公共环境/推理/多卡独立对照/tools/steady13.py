from paired13 import *
import random
SERVICES={27:('ms8b','ms8kb'),59:('ms8c','ms8kc')}
@lru_cache(None)
def verify_roll(seed):
    a,b=SERVICES[seed]
    items=[]
    for tag in [a,b]:
        cfg=server(tag)
        assert cfg['tp']==8 and cfg['dp']==1 and cfg['slots']==32 and cfg['budget']==8192
        rec=read(tag,'rolling')
        check_progress(rec)
        assert len(rec)==12 and rec[-1]['ts']+rec[-1]['sec']<=cfg['stop']
        expected=[]
        for n in range(-1,3):
            windows=[8,16,32]
            k=(n+seed)%3
            expected.extend((n,w)for w in windows[k:]+windows[:k])
        assert [(z['rep'],z['cap'])for z in rec]==expected
        seen=set()
        for z in rec:
            rep,cap=z['rep'],z['cap']
            assert z['tag']==tag and z['seed']==seed and z['b']==64 and z['tokens']==6784 and z['ts']>cfg['start'] and z['ts']<cfg['stop']
            assert [v['i']for v in z['rows']]==list(range(64))
            assert cap in (8,16,32) and rep in range(-1,3)
            assert counts(z,'prompt_tokens_total')==36864 and counts(z,'generation_tokens_total')==6784 and counts(z,'request_success_total')==64
            assert counts(z,'prefix_cache_hits_total')==counts(z,'num_preemptions_total')==0
            assert len(z['delta'])==1 and not any(k.startswith('spec_decode_') and v for k,v in z['delta'][0].items())
            check_close(z['tps'],6784/z['sec'])
            plan=[(128,64,'report'),(640,96,'code'),(256,224,'math'),(128,32,'json'),
                  (1536,64,'report'),(384,192,'code'),(1024,48,'math'),(512,128,'json')]*8
            random.Random(f'shift:{seed}:{rep}:{cap}').shuffle(plan)
            marks=[]
            for s,row,kind in zip(plan,z['rows'],z['kinds'],strict=True):
                assert (row['s'],row['n'],kind)==s and row['q']not in seen and row['server']==0
                seen.add(row['q'])
                assert 0<=row['begin']<=row['first']<=row['last']<=row['end']<=z['sec']
                assert len(row['q'])==len(row['a'])==64
                check_close(row['ttft'],(row['first']-row['begin'])*1000)
                check_close(row['tpot'],(row['last']-row['first'])*1000/(row['n']-1))
                check_close(row['e2e'],(row['end']-row['begin'])*1000)
                marks.extend([(row['begin'],1),(row['end'],-1)])
            peak=max(__import__('itertools').accumulate(s for _,s in sorted(marks)))
            assert peak<=cap
        items.append(rec)
    for x,y in zip(*items,strict=True):
        assert (x['rep'],x['cap'],x['kinds'])==(y['rep'],y['cap'],y['kinds'])
        assert [(u['i'],u['q'],u['s'],u['n']) for u in x['rows']]==[(u['i'],u['q'],u['s'],u['n']) for u in y['rows']]
    return list(zip(*items))
def rolling():
    g=defaultdict(list);seen=set()
    for seed in SERVICES:
        for a,b in verify_roll(seed):
            if a['rep']<0:continue
            assert not seen.intersection(t['q']for t in a['rows'])
            seen.update(t['q']for t in a['rows'])
            g[a['cap']].append((a,b))
    assert len(seen)==1152
    def score(pairs):
        def proc(i):
            obs=[v[i]for v in pairs];rs=[v for o in obs for v in o['rows']]
            z=describe(obs)
            return dict(**z,elapsed=sum(q['sec']for q in obs),queued95=p95(v['end'] for v in rs)*1000,
                    output=sum(q['tokens']for q in obs))
        l,r=proc(0),proc(1)
        gains=[b['tps']/a['tps']-1 for a,b in pairs]
        return dict(x=l,y=r,gain=r['tps']/l['tps']-1,total=l['elapsed']/r['elapsed']-1,min=min(gains),passes=sum(q>=.2 for q in gains))
    assert all(len(g[k])==6 for k in (8,16,32))
    return {str(k):score(g[k])for k in [8,16,32]}|{'all':score(sum(g.values(),[]))}
if __name__=='__main__':
    print(json.dumps(rolling(),indent=1))
