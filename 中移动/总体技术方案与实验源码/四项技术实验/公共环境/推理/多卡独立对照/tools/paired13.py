"""Recompute the independent TP/DP results. Python 3.11+ standard library only."""
import csv,hashlib,json,math,os,statistics as st,sys
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'raw'
sys.path.insert(0,str(ROOT/'src'))
from topology13 import read_topology,plan
BASE=((1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512))
GRID=BASE+((16,128,128),(32,128,128),(32,128,512),(32,512,128),(32,1024,64),(32,384,256),(64,128,128))
DENSE=tuple((n,128,128)for n in (1,4,8,16,32,64))
CHECK=tuple(GRID[i] for i in (0,4,6,7,8,9,10,11,12))
CASES={
 'relocate':('mp8r','mp8k','grid',GRID,1,5),
 'dual':('mp2a','mp2d','base',BASE,1,5),
 'native2':('mp2a','md2','base',BASE,1,5),
 'native4':('mp4a','md4','dense',DENSE,1,5),
 'connected':('mp8a','mp44a','grid',GRID,1,5),
 'four':('ms4a','ms22a','grid',GRID,1,5),
 'A':('ms8a','ms44a','grid',GRID,1,5),
 'B':('ms8b','ms44b','check',CHECK,27,7),
 'C':('ms8c','ms44c','check',CHECK,59,7),
 'builtin':('ms8a','md8','grid',GRID,1,5),
 'cross4':('ms4a','ms4k','grid',GRID,1,5),
 'early4':('ms4a','ms4u','grid',GRID,1,5),
 'early4b':('ms4b','ms4u','check',CHECK,27,7),
 'opt4':('ms4a','ms4f','grid',GRID,1,5),
 'repeat4':('ms4b','ms4f','check',CHECK,27,7),
 'confirm4':('ms4c','ms4f','check',CHECK,59,7),
 'direct8':('ms8a','ms8d','grid',GRID,1,5),
 'tuned8':('ms8a','ms8k','grid',GRID,1,5),
 'repeat8':('ms8b','ms8kb','check',CHECK,27,7),
 'confirm8':('ms8c','ms8kc','check',CHECK,59,7),
 'same_layout':('md8','ms44a','grid',GRID,1,5)
}
TITLE={'dual':'双卡短消息','native2':'双卡拆分','native4':'四卡连通','connected':'八卡连通','four':'四卡分组','A':'八卡分组 A','B':'八卡分组 B','C':'八卡分组 C','builtin':'内置 DP','same_layout':'同布局分流'}
TITLE.update(relocate='连通组归约',early4='四卡初调 A',early4b='四卡初调 B',confirm4='四卡优化 C',opt4='四卡优化 A',repeat4='四卡优化 B',cross4='四卡归约',direct8='八卡直写',tuned8='八卡归约 A',repeat8='八卡归约 B',confirm8='八卡归约 C')
IMPL={'vx8k','mp8k','ms4f','ms4u','mp2d','ms4k','ms8d','ms8k','ms8kb','ms8kc'}
def j(f):return json.loads(Path(f).read_bytes())
@lru_cache(None)
def read(t,k):return list(map(json.loads,(D/t/(k+'.jsonl')).read_bytes().splitlines()))
@lru_cache(None)
def server(t):
    v=j(D/t/'runner.json')
    assert v['tag']==t and 'ready' in v and v['rc']==0,t
    cmd=v['cmd']; assert not any(x.startswith(('--speculative','--quantization')) for x in cmd)
    def param(name,default=None):
        assert cmd.count('--'+name)<=1
        return cmd[cmd.index('--'+name)+1] if '--'+name in cmd else default
    assert param('dtype')=='bfloat16' and param('attention-backend')=='FLASH_ATTN'
    assert param('max-model-len')=='8192' and param('pipeline-parallel-size')=='1'
    assert param('gpu-memory-utilization')=='0.84'
    assert param('worker-cls')==('mpworker.Worker13' if t in IMPL else None),t
    assert '--enable-prefix-caching'in cmd and '--language-model-only'in cmd
    tp=int(param('tensor-parallel-size'));dp=int(param('data-parallel-size','1'))
    assert dp*tp==len(v['cards']) and len(set(v['cards']))==len(v['cards'])
    if t in IMPL:
        if t=='mp2d':impl,lim='direct',4
        elif t=='ms8d':impl,lim='direct',12
        elif t=='ms4k':
            # This first serving attempt is fixed. Do not retroactively select it on repeat runs.
            impl,lim='staged',32
        else:
            plan=j(D/('tuned4.json' if t=='ms4u' else f'final{tp}.json'));impl,lim=plan['algorithm'],plan['rows']
            if t!='ms4u':lim=min(32,lim)
            assert int(v['env']['MP13_CUT'])==plan['cut']
        assert int(v['env']['MP13_ROWS'])==lim
        assert Path(v['env'].get('MP13_LIB','libdirect.so')).name==f'lib{impl}.so'
        for rank in range(tp):
            rec=j(D/t/f'peer_{rank}.json')
            assert (rec['limit'],rec['error'],rec['rank'],rec['size'])==(lim,0,rank,tp)
            if t!='mp2d':
                from probe13 import verify
                variant=impl if t in ('ms8d','ms4k')else'tuned'if t=='ms4u'else'optimized'
                if t=='mp8k':
                    moved=verify('moved8')
                    assert moved['devices']==','.join(map(str,v['cards']))
                    assert moved['hash']==rec['sha256']
                assert rec['library']==f'lib{impl}.so' and rec['sha256']==verify(variant+str(tp))['hash']
                if variant in ('tuned','optimized'):
                    assert rec['cut']==plan['cut']
                    if rec['cut']:assert rec['secondary']==verify('direct'+str(tp))['hash']
            seen=set()
            for z in rec['observations']:
                import ast
                shape=ast.literal_eval(z['shape'])
                enabled=len(shape)==2 and shape[1]==5120 and 0<shape[0]<=lim
                assert z['direct']==enabled
                if z['graph'] and enabled:seen.add(shape[0])
            assert 1 in seen and all(n<=lim for n in seen)
    else:assert 'MP13_ROWS' not in v['env']
    meta=(D/t/'service.log').read_text(errors='replace')
    assert 'speculative_config=None' in meta and 'Model loading took' in meta,t
    assert v['env']['CUDA_VISIBLE_DEVICES']==','.join(map(str,v['cards']))
    return dict(tag=t,cards=v['cards'],tp=tp,dp=dp,slots=int(param('max-num-seqs')),budget=int(param('max-num-batched-tokens')),
       checkpoint=v['checkpoint'],ready=v['ready'],start=v['ts'],stop=v['end_ts'],memory=param('gpu-memory-utilization'),
       control=param('worker-cls','vLLM'))
def topology():
    topo=read_topology((D/'topology.txt').read_text())
    result={}
    for kind,dev in [('connected',range(8,16)),('separated',range(4,12))]:
        q=plan(topo,list(dev),True)
        assert q==j(D/(kind+'.json'))
        assert len(q['candidates'])==35
        assert plan(topo,list(dev),False)['groups']==[list(dev)]
        result[kind]=q
    return result
def summary(tags):
    obs=[server(t)for t in tags]
    cards=sum((z['cards']for z in obs),[])
    assert len(set(cards))==len(cards)
    assert len({z['tp']for z in obs})==1 and all(z['checkpoint']==obs[0]['checkpoint']for z in obs)
    return dict(tags=tags,cards=sorted(cards),tp=obs[0]['tp'],replicas=sum(z['dp']for z in obs),
            slots=sum(z['dp']*z['slots']for z in obs),budget=sum(z['dp']*z['budget']for z in obs),
            checkpoint=obs[0]['checkpoint'],start=min(o['start'] for o in obs),stop=max(o['stop'] for o in obs))
def p95(seq):
    v=sorted(seq);i=(len(v)-1)*.95;r=math.floor(i)
    return v[r]+(i-r)*(v[min(r+1,len(v)-1)]-v[r])
def check_close(x,y):
    assert math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-7),(x,y)
def digest(records):
    return hashlib.sha256(''.join(x['q']for x in records).encode()).hexdigest()
def counts(r,k):
    z=[v.get(k,0)for v in r['delta']]
    assert all(v>=0 and math.isfinite(v) and v==int(v)for v in z)
    return sum(map(int,z))
def check_progress(rows):
    assert all(math.isfinite(r['sec'])and r['sec']>0 and r['ts']>0 for r in rows)
    assert all(a['ts']+a['sec']<=b['ts'] for a,b in zip(rows,rows[1:]))

@lru_cache(None)
def run(tag,name,seed,reps,loads):
    a=read(tag,name);assert len(a)==(reps+1)*len(loads)
    apps=a[0]['tags'];assert apps[0]==tag
    import random
    check_progress(a)
    order=list(loads)
    if seed!=1:random.Random(seed*836).shuffle(order)
    assert [tuple(r[z]for z in ('b','s','n','rep')) for r in a]==[(*k,n)for k in order for n in range(-1,reps)]
    config=summary(apps)
    assert a[-1]['ts']+a[-1]['sec']<=config['stop']
    assert config['budget']==8192 and config['slots']==32
    groups=defaultdict(list);digests=set()
    for row in a:
        b,s,n=key=(row['b'],row['s'],row['n'])
        assert row['seed']==seed and key in loads and row['rep'] in range(-1,reps)
        assert row['chunk']==8192 and row['kind']=='report'and row['tags']==apps
        assert len(row['rows'])==b and row['tokens']==n*b
        assert config['start']<row['ts']<config['stop']
        check_close(n*b/row['sec'],row['tps'])
        assert len(row['delta'])==len(apps)
        assert counts(row,'prefix_cache_hits_total')==counts(row,'num_preemptions_total')==0
        assert (counts(row,'request_success_total'),counts(row,'generation_tokens_total'),counts(row,'prompt_tokens_total'))==(b,n*b,s*b),(tag,key,row['delta'])
        assert not any(k.startswith('spec_decode_') and v for d in row['delta']for k,v in d.items())
        for i,d in enumerate(row['delta']):
            nreq=sum(u['server']==i for u in row['rows'])
            assert tuple(d.get(k,0)for k in ['request_success_total','generation_tokens_total','prompt_tokens_total'])==(nreq,n*nreq,s*nreq)
        for i,z in enumerate(row['rows']):
            assert z['i']==i and z['s']==s and z['n']==n and z['q']not in digests and len(z['q'])==len(z['a'])==64
            assert z['server']==(i+row['rep'])%len(apps)
            assert 0<=z['begin']<=z['first']<=z['last']<=z['end']<=row['sec']
            check_close(z['e2e'],(z['end']-z['begin'])*1000)
            check_close(z['ttft'],(z['first']-z['begin'])*1000)
            check_close(z['tpot'],(z['last']-z['first'])*1000/(z['n']-1))
            digests.add(z['q'])
        groups[key].append(row)
    for k,q in groups.items():
        assert [x['rep']for x in q]==list(range(-1,reps))
    assert set(groups)==set(loads)
    return config,{k:g[1:]for k,g in groups.items()}
def describe(r):
    q=[z for b in r for z in b['rows']]
    return dict(tps=st.median(b['tps'] for b in r),sec=st.median(b['sec'] for b in r),
       ttft=st.median(z['ttft']for z in q),tpot=st.median(z['tpot'] for z in q),
       head95=p95(z['ttft']for z in q),last95=p95(z['e2e'] for z in q))
@lru_cache(None)
def paired(name):
    a,b,typ,loads,seed,reps=CASES[name]
    ca,x=run(a,typ,seed,reps,loads)if name!='native4'else run(a,'grid',seed,reps,GRID)
    cb,y=run(b,'hold' if name=='confirm4' else typ,seed,reps,loads)
    assert all(ca[k]==cb[k]for k in ('cards','checkpoint','slots','budget'))
    assert ca['stop']<cb['start'] or cb['stop']<ca['start']
    if b in IMPL:
        assert ca['tp']==cb['tp'] and ca['replicas']==cb['replicas']==1
    if name in ('A','B','C'):
        planned=topology()['separated']
        assert planned['cards']==ca['cards']
        assert [server(t)['cards']for t in cb['tags']]==planned['groups']
        assert ca['tp']==8 and cb['tp']==4
    if name in ('connected','relocate'):
        assert ca['cards']==topology()['connected']['cards']
    if name=='relocate':
        assert cb['stop']<ca['start']
        assert j(D/'ms8k/peer_0.json')['sha256']==j(D/'mp8k/peer_0.json')['sha256']
        prior=read('ms8a','grid')
        assert [[v['q'] for v in r['rows']]for r in prior]==[[v['q']for v in r['rows']]for r in read(a,typ)]
    cells={}
    for k in loads:
        u=describe(x[k]);v=describe(y[k]);pairs=[]
        for e,f in zip(x[k],y[k],strict=True):
            assert e['rep']==f['rep']
            assert [(z['q'],z['s'],z['n'])for z in e['rows']]==[(z['q'],z['s'],z['n'])for z in f['rows']]
            same=sum(p['a']==q['a']for p,q in zip(e['rows'],f['rows'],strict=True))
            pairs.append(dict(rep=e['rep'],q=digest(e['rows']),tokens=e['tokens'],times=[e['sec'],f['sec']],tps=[e['tps'],f['tps']],gain=f['tps']/e['tps']-1,same=same))
        wins=sum(j['gain']>=.2 for j in pairs)
        cells[k]=dict(x=u,y=v,pairs=pairs,gain=v['tps']/u['tps']-1,low=min(j['gain']for j in pairs),
             high=max(j['gain']for j in pairs),same=sum(j['same']for j in pairs),count=k[0]*reps,pass_n=wins)
    return ca,cb,cells
def total(names,subset=None):
    x=y=tok=hits=group=up=requests=0;qs=set()
    for name in names:
        for key,g in paired(name)[2].items():
            if subset and key not in subset:continue
            group+=1;up+=g['gain']>=.2
            for obj in g['pairs']:
                sig=obj['q'];assert sig not in qs;qs.add(sig)
                x+=obj['times'][0];y+=obj['times'][1];tok+=obj['tokens'];hits+=obj['gain']>=.2;requests+=key[0]
    return dict(count=len(qs),requests=requests,tokens=tok,ref=x,opt=y,a=tok/x,b=tok/y,gain=x/y-1,over=hits,group=group,up=up)
def micro(key):
    files=sorted((D/'micro13').glob(key+'_r*.jsonl'))
    sets=[list(map(json.loads,p.read_bytes().splitlines()))for p in files]
    assert len(sets)==int(key[-1]) and all(len(t)==13 for t in sets)
    result={}
    for row in zip(*sets,strict=True):
        assert [q['rank'] for q in row]==list(range(len(sets)))
        assert all(q['rows']==row[0]['rows'] and q['checked']==17 and q['elements']==17*q['rows']*5120 and q['mismatch']==0 for q in row)
        item={}
        for k in ('base','direct'):
            v=[max(t)for t in zip(*(q[k]for q in row),strict=True)]
            assert len(v)==11 and min(v)>0
            item[k]=st.median(v)
        item.update(n=sum(t['elements']for t in row),error=sum(t['mismatch']for t in row),other=sum(t['base_mismatch']for t in row))
        result[row[0]['rows']]=item
    return result
def simple_score(a,b,subject):
    def scores(tag):
        arr=sorted(read(tag,subject),key=lambda z:z['i'])
        assert len(arr)==(1346 if subject=='ceval'else 1319)
        assert [t['i']for t in arr]==list(range(1,len(arr)+1))
        for o in arr:
            assert o['hit']==(o['pred'] is not None and (o['pred']==o['gold'] if subject=='ceval'else Decimal(o['pred'])==Decimal(o['gold'])))
        return arr
    ma,mb=[j(D/t/(subject+'.meta'))for t in (a,b)]
    stamp=j(D/'inventory.json')['inputs']['CE' if subject=='ceval' else 'GSM']['sha256']
    assert ma['digest']==mb['digest']==stamp and ma['threads']==mb['threads']==16
    u,v=scores(a),scores(b)
    for tag,meta,arr in zip([a,b],[ma,mb],[u,v],strict=True):
        assert meta['tag']==tag and meta['ds']==subject
        devices=meta.get('sources',[tag])
        delta=meta['delta']if isinstance(meta['delta'],list)else[meta['delta']]
        assert devices[0]==tag and len(delta)==len(devices)
        assert {q.get('server',0)for q in arr}==set(range(len(devices)))
        for i,d in enumerate(delta):
            tasks=[q for q in arr if q.get('server',0)==i]
            assert d['request_success_total']==len(tasks)
            assert d['prompt_tokens_total']==sum(q['s']for q in tasks)
            assert d['generation_tokens_total']==sum(q['n']for q in tasks)
            assert not any(k.startswith('spec_decode_') and x for k,x in d.items())
        assert meta['n']==len(arr) and meta['hit']==sum(z['hit']for z in arr)
    assert [(t['q'],t['s'],t['gold'])for t in u]==[(t['q'],t['s'],t['gold'])for t in v]
    q=list(zip(u,v))
    return dict(n=len(q),x=sum(i['hit']for i,j in q),y=sum(j['hit']for i,j in q),lost=sum(i['hit'] and not j['hit']for i,j in q),
           fixed=sum(j['hit'] and not i['hit'] for i,j in q),pred=sum(i['pred']==j['pred']for i,j in q),same=sum(i['a']==j['a']for i,j in q))
if __name__=='__main__':
    for name in sys.argv[1:]or CASES:
        a,b,c=paired(name)
        print(name,a['tags'],b['tags'],total([name]))
        for k,t in c.items():print(k,*(round(t[i]['tps'],2)for i in ('x','y')),round(t['gain']*100,2),t['pass_n'])

def mixed(typ,mode):
    items=[r for r in read('routes','new22_'+typ) if r['rep']>=0 and r['mode']==mode]
    assert [r['rep']for r in items]==list(range(5)),(typ,mode)
    for r in items:
        assert r['servers']==['ms22a','ms22b']
        assert r['devices']=={t:server(t)['cards']for t in r['servers']}
        assert sorted(z['request']for z in r['rows'])==list(range(32 if typ=='affinity'else 24))
        assert (len(r['faults'])==1)==(typ=='fail')
        assert sum(z['n']for z in r['rows'])==r['n']==(1536 if typ=='affinity'else 2736)
        check_close(r['n']/r['sec'],r['tps'])
        finished={}
        for z in r['rows']:
            last=finished.get(z['session'])
            if last is not None:assert z['begin']>=last['done']and z['turn']==last['turn']+1
            else:assert z['turn']==0
            finished[z['session']]=z
    return items
def control(typ):
    methods=['rr','least','cost','sticky']if typ=='affinity'else['rr']if typ=='fail'else['rr','least','cost']
    groups={key:mixed(typ,key)for key in methods}
    state=None
    for k,v in groups.items():
        x=[[(z['q'],z['s'],z['n'],z['session'],z['turn'])for z in sorted(q['rows'],key=lambda r:r['request'])] for q in v]
        if state is None:state=x
        assert x==state
    def each(v):
        rows=[r for q in v for r in q['rows']]
        hit=sum(counts(r,'prefix_cache_hits_total')for r in v)
        asked=sum(counts(r,'prefix_cache_queries_total')for r in v)
        assert asked==sum(z['s']for z in rows)
        return dict(rate=st.median(r['tps']for r in v),sec=st.median(r['sec']for r in v),p95=p95(r['e2e']for r in rows),
            back=sum(z['same_host']for z in rows),hit=hit,ratio=hit/asked,split=[sum(z['n']for z in rows if z['target']==i)/len(v)for i in [0,1]],
            per_turn=[st.median(z['ttft']for z in rows if z['turn']==i)for i in range(4 if typ=='affinity'else 1)])
    return {m:each(v)for m,v in groups.items()}
def recover():
    for tag in ('ms22a','ms22b','ms22c'):server(tag)
    z=read('fault','ms22'); rs=[r for r in z if r['event']=='batch']
    assert len(rs)==16 and [r['index']for r in rs]==list(range(16))
    req=[q for v in rs for q in v['rows']]
    assert sorted(q['job']for q in req)==list(range(128))and len({q['q']for q in req})==128
    assert sum(q['n']for q in req)==12288 and [q['job']for q in req if q['error']]==[32]
    assert sum(len(q['tries'])-1 for q in req)==1
    assert len({q['answer']for q in z if q['event']=='warm'})==1
    close=next(q for q in z if q['event']=='client_close')
    assert not close['done']and close['retries']==0
    return z

def interrupted():
    root=ROOT/'中断现场'/'ms8d_first'
    if not root.exists():root=ROOT/'interrupted'/'ms8d_first'
    if not root.exists():return []
    hist=j(root/'interrupted.json');meta=j(root/'runner.json')
    assert hist['partial_gsm']==936 and hist['completed_grid']==78
    assert meta['checkpoint']==j(D/'ms8d'/'runner.json')['checkpoint']
    assert meta['cmd'][3:]==j(D/'ms8d'/'runner.json')['cmd'][3:]
    assert meta['env']['MP13_ROWS']=='12' and 'rc'not in meta and 'ready'in meta
    assert not (root/'gsm.meta').exists()
    assert len((root/'gsm.jsonl').read_bytes().splitlines())==hist['partial_gsm']
    pilot=list(map(json.loads,(root/'grid.jsonl').read_bytes().splitlines()))
    rep=read('ms8d','grid')
    assert len(pilot)==len(rep)==78
    result=[]
    for q,r in zip(pilot,rep,strict=True):
        assert all(q[k]==r[k]for k in ('b','s','n','seed','rep','tokens','tags'))
        assert digest(q['rows'])==digest(r['rows'])
        assert q['tokens']==sum(z['n']for z in q['rows'])==q['b']*q['n']
        check_close(q['tps'],q['tokens']/q['sec'])
        assert counts(q,'request_success_total')==q['b']
        if q['rep']>=0:result.append([q['b'],q['s'],q['n'],q['rep']+1,q['tokens'],q['sec'],r['sec'],q['tps'],r['tps'],digest(q['rows'])])
    return result
