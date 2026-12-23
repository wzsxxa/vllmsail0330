"""Paired measurements on a live native DP instance, independent of the TP layout benchmark."""
from paired13 import *
COUNTS={'md2':(4,4,221),'md4':(4,6,222),'md8':(8,6,903)}
def valid(t,k):
    setup=server(t)
    assert setup['dp']==2 and setup['tp']==int(t[2:])//2
    count,reps,seed=COUNTS[t];reps=4 if k=='cold' else reps
    arr=read(t,k)
    rotate=t=='md8' and k=='native'
    size=3 if rotate else 2
    assert len(arr)==size*(reps+1)
    seen=set()
    for i in range(-1,reps):
        pair=arr[size*(i+1):size*(i+2)]
        from itertools import permutations
        order=list(list(permutations(('native','place','rotate')))[i%6]) if rotate else (['native','place'] if i%2==0 else ['place','native'])
        assert [r['mode']for r in pair]==order
        sig=None
        for r in pair:
            assert r['rep']==i and r['tag']==t and r['seed']==seed
            assert r['profile']==('cold'if k=='cold' else 'live')
            assert len(r['times'])==len(r['delta'])==4 and len(r['rows'])==count*4
            check_close(r['sec'],sum(r['times']));check_close(r['tps'],count*96/r['sec'])
            inp=[(z['q'],z['session'],z['turn'],z['s'],z['n'],z['number'],z['gold'])for z in r['rows']]
            if sig is None:sig=inp
            else:assert sig==inp
            assert sum(z['s']for z in r['rows'])==count*4*4608
            for ix,d in enumerate(r['delta']):
                sel=[z for z in r['rows'] if z['turn']==ix]
                assert sorted(z['session']for z in sel)==list(range(count))
                assert all(0<=z['begin']<z['end']<=r['times'][ix] for z in sel)
                assert d.get('request_success_total')==count and d.get('generation_tokens_total')==24*count and d.get('num_preemptions_total')==0
                assert d['prefix_cache_queries_total']==d['prompt_tokens_total']==count*4608
                if k=='cold' or not ix:assert d.get('prefix_cache_hits_total',0)==0
                if r['mode']!='native':
                    assert {u['rank']for u in sel}=={0,1}
                    assert [sum(z['s']for z in sel if z['rank']==j)for j in [0,1]]==[2304*count]*2
                else:assert all(u['rank']is None for u in sel)
            for sid in range(count):
                sel=[z for z in r['rows']if z['session']==sid]
                if r['mode']=='rotate':assert all(z['rank']!=b['rank']for z,b in zip(sel,sel[1:]))
                else:assert len({z['rank']for z in sel})==1
                assert len({z['number']for z in sel})==4
            for z in r['rows']:
                assert len(z['ids'])==z['n']==24 and z['hit']==(z['gold']==z['pred'])
                assert len(z['gold'])==6 and z['gold'].isdigit()
                assert hashlib.sha256(json.dumps(z['ids'],separators=(',',':')).encode()).hexdigest()==z['a']
        assert not seen.intersection(x[0]for x in sig)
        seen.update(x[0]for x in sig)
    return {m:[q for q in arr if q['mode']==m and q['rep']>=0]for m in (['native','place','rotate'] if rotate else ['native','place'])}
def result(t,k='native',paired=False,method='native'):
    g=valid(t,k);groups={m:g[m]for m in (method,'place')}; n,reps,seed=COUNTS[t]
    if k=='cold'or paired:
        other=valid(t,'native'if k=='cold' else'cold')
        for m in groups:
            groups[m]=groups[m][:4]
            assert [[z['q']for z in q['rows']]for q in groups[m]]==[[z['q']for z in q['rows']] for q in other[m][:4]]
    return comparison(t,k,*groups.values())
def comparison(t,k,a,b):
    def score(arr):
        z=[v for a in arr for v in a['rows']]
        times=[st.median(q['times'][i]for q in arr)for i in range(4)]
        tokens=sum(q['n']for q in z)
        return dict(ttft=st.median(q['ttft']for q in z),head95=p95(q['ttft']for q in z),p95=p95(q['e2e']for q in z),
                tokens=tokens,requests=len(z),right=sum(q['hit']for q in z),
                hit=counts({'delta':[v for q in arr for v in q['delta']]},'prefix_cache_hits_total')/sum(q['s']for q in z),
                times=times,sec=st.median(q['sec']for q in arr),rate=st.median(q['tps']for q in arr),
                total=tokens/sum(q['sec']for q in arr),elapsed=sum(q['sec']for q in arr))
    x,y=map(score,(a,b))
    ratios=[v['tps']/u['tps']-1 for u,v in zip(a,b,strict=True)]
    return dict(t=t,case=k,reps=len(ratios),x=x,y=y,ratios=ratios,gain=y['rate']/x['rate']-1,
                aggregate=y['total']/x['total']-1,passed=sum(z>=.2 for z in ratios),
                same=sum(g['a']==h['a']for p,q in zip(a,b,strict=True)for g,h in zip(p['rows'],q['rows'],strict=True)))
if __name__=='__main__':
    for t in sys.argv[1:] or COUNTS:
        for k in ('native','cold') if t!='md2' else ('native',):
            r=result(t,k);print(t,k,r['passed'],r['reps'],*(round(z*100,2)for z in (min(r['ratios']),r['gain'],r['aggregate'])))
            for m in ['x','y']:
                print(m,*(round(r[m][j],2)for j in ['hit','rate','total','right','requests','sec','p95']))

def one(t):
    a={'md2':'mt2','md4':'mt4','md8':'ms8b'}[t];u=server(a);v=server(t)
    assert u['cards']==v['cards'] and u['tp']==v['tp']*2 and u['dp']==1 and u['slots']==32 and u['budget']==8192
    assert u['checkpoint']==v['checkpoint']
    x=read(a,'one');y=valid(t,'native')['place']
    count,reps,seed=COUNTS[t]
    assert [z['rep']for z in x]==list(range(-1,reps))
    for item,target in zip(x[1:],y,strict=True):
        assert item['seed']==seed and item['mode']=='native' and item['profile']=='one'
        assert item['tag']==a and len(item['rows'])==count*4
        check_close(item['sec'],sum(item['times']))
        check_close(item['tps'],count*96/item['sec'])
        for j,d in enumerate(item['delta']):
            assert d.get('request_success_total')==count and d.get('generation_tokens_total')==24*count
            assert d['prefix_cache_queries_total']==d['prompt_tokens_total']==count*4608
            assert not d['num_preemptions_total']
            if j==0:assert not d['prefix_cache_hits_total']
        for z,r in zip(item['rows'],target['rows'],strict=True):
            assert all(z[k]==r[k]for k in ['q','n','session','turn','s','gold','number'])
            assert z['rank'] is None and len(z['ids'])==24 and z['hit']==(z['pred']==z['gold'])
            assert hashlib.sha256(json.dumps(z['ids'],separators=(',',':')).encode()).hexdigest()==z['a']
    return comparison(t,'one',x[1:],y)
