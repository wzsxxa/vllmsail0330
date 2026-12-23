"""Check the six additional input/output combinations and report whole cohorts."""
from data import *
def readedge(tag1):
    raw=rows(tag1,'edge')
    assert len(raw)==155 and [v['stage']for v in raw]==['probe']*6+['recover']*5+['trial']*144
    assert delta(raw,'prefix_cache_hits_total')==0
    for v in raw:
        assert abs(v['n']/v['sec']-v['tps'])<.00001 and v['dig'][str(v['n'])]==v['a']
    return raw[6:11],raw[11:]
def edge(d,chapter):
    single=chapter==11
    ext='15'if single else '23'
    tags=['e'+k+ext for k in ('b','2','3')]
    prev='sr2b'if single else 'tb67b'
    targets=fields(rawrows(prev,2,'rep_b'),'q')
    assert all(tag(t)['checkpoint']==tag(tags[0])['checkpoint']and tag(t)['cards']==tag(tags[0])['cards']for t in tags)
    waves=[readedge(t)for t in tags]
    groups=[]
    for t,(reco,v)in zip(tags,waves):
        assert fields(reco,'q')==targets
        g=group(v,lambda r:(r['s'],r['n']))
        assert len(g)==6 and all(fields(u,'rep')==list(range(24))for u in g.values())
        assert all(len(set(fields(q,'q')))==1 for q in group(v,lambda r:(r['s'],r['rep'])).values())
        for L in [2048,4096,7168]:
            assert len(set(q['q']for q in v if q['s']==L))==24
        assert all(len(set(z['dig']['32']for z in p))==1 for p in group(v,lambda r:(r['s'],r['rep'])).values()if len(p)>1)
        print(t,'recovery',round(mf(reco,'tps'),4),round(reco[3]['tps'],4),'same first tokens by length',sum(len(set(r['dig']['32'] for r in q))==1 for q in group(v,lambda r:(r['s'],r['rep'])).values() if len(q)>1))
        groups.append(g)
    result=[]
    for s,n in groups[0]:
        a,b,c=(g[s,n]for g in groups)
        assert fields(a,'q')==fields(b,'q')==fields(c,'q')
        first=mf(a,'ttft')/1000/mf(a,'sec')
        speeds=[mf(z,'tps')for z in (a,b,c)]
        passes=[sum(s['tps']/t['tps']>=1.2 for s,t in zip(z,a))for z in (b,c)]
        result.append([s,n,fmt(speeds[0]),pct(first,1),up(speeds[0],speeds[1]),passes[0],up(speeds[0],speeds[2]),passes[1]])
        print(s,n,[round(u,2)for u in speeds],*[fmt(mf(r,'ttft'))for r in [a,b,c]],*[fmt(acceptance(r)['per'])for r in [b,c]])
    d.add('edge'+str(chapter),'固定输入后改变回答长度的'+('单卡' if single else '双卡')+'独立对照','9 8 11 11 12 9 12 9','输入|输出|原吞吐|TTFT 占比|两步增幅|通过数|三步增幅|通过数',result,
        ' '.join(tags)+' · edge.jsonl · '+prev+' / rep_b · src/edges.py')
def boundary11(d):edge(d,11)
def boundary13(d):edge(d,13)
