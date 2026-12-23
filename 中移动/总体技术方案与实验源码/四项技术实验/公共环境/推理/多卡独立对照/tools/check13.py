"""Recompute a stratified interval and the headline metrics from matched observations."""
from paired13 import *
import random
from route13 import one,result
from tune13 import tune
from refine13 import refine
from steady13 import rolling
from probe13 import verify
from pick13 import proposal
QTESTS=[('四卡初次','ms4b','ms4k'),('四卡初调','ms4b','ms4u'),('四卡调整','ms4b','ms4f'),('八卡初次','ms8a','ms8d'),('八卡调整','ms8a','ms8k'),('八卡复评','ms8b','ms8kb'),
        ('八卡拆分','ms8a','ms44a'),('连通组拆分','mp8a','mp44a')]
FAMILIES={'八卡连通':['relocate'],'调参前四卡':['cross4'],'调参前八卡':['direct8'],'四卡初调':['early4'],'四卡首轮':['opt4'],'四卡复测':['repeat4','confirm4'],
          '八卡首轮':['tuned8'],'八卡复测':['repeat8','confirm8'],'八卡拆分首轮':['A'],'八卡拆分复测':['B','C']}
MATCHED=(('四卡归约','opt4','repeat4','confirm4'),('八卡归约','tuned8','repeat8','confirm8'),('八卡拆组','A','B','C'))
def same_mix():
    series={}
    digests={}
    for title,*keys in MATCHED:
        values={}
        for name,key in zip('ABC',keys,strict=True):
            ca,cb,groups=paired(key)
            assert ca['cards']==cb['cards']
            before=ca['stop']<cb['start']
            assert before==(name!='B' if title=='八卡拆组' else name!='C'),key
            n=5 if name=='A' else 7
            q=total([key],CHECK)
            assert q['count']==len(CHECK)*n and q['group']==len(CHECK)
            assert q['tokens']==n*sum(b*o for b,s,o in CHECK)
            assert q['requests']==n*sum(b for b,s,o in CHECK)
            signed=tuple(tuple(t['q'] for t in groups[k]['pairs'])for k in CHECK)
            assert digests.setdefault(name,signed)==signed
            values[name]=dict(key=key,baseline_first=before,**q)
        series[title]=values
    return series
@lru_cache(None)
def interval(names,repeats=12000,seed=85017):
    # Resample complete matched two-side timings and preserve every load and seed as a stratum.
    bags=[[p['times'] for p in v['pairs']]for name in names for v in paired(name)[2].values()]
    rng=random.Random(seed)
    series=[]
    for i in range(repeats):
        a=b=0.0
        for bag in bags:
            for x,y in rng.choices(bag,k=len(bag)):a+=x;b+=y
        series.append(a/b-1)
    series.sort()
    def quant(p):
        s=p*(repeats-1);q=math.floor(s)
        return series[q]+(s-q)*(series[q+1]-series[q])
    return dict(lo=quant(.025),high=quant(.975),reps=repeats,seed=seed)
def stats(keys):
    q=total(keys)
    z=[g['gain']for x in keys for g in paired(x)[2].values()]
    return dict(**q,min_med=min(z),max_med=max(z),**interval(tuple(keys)))
def summary13():
    from clean13 import verify_recompile
    from capture13 import startup
    capture=startup()
    picks=[]
    for n in (4,8):
        for alg in ('direct','staged','tuned','optimized'):verify(alg+str(n))
        assert proposal(n,False)==j(D/f'choice{n}.json')
        assert tune(n)==j(D/f'tuned{n}.json')
        assert refine(n)==j(D/f'final{n}.json')
        picks.append(dict(**{k:v for k,v in refine(n).items() if k!='candidates'},service_rows=min(32,refine(n)['rows'])))
    families={k:stats(g)for k,g in FAMILIES.items()}
    fixed={name:total([name])for name in CASES}
    for group in (('A','B','C'),('tuned8','repeat8','confirm8'),('opt4','repeat4','confirm4')):
        prior=set()
        for name in group:
            a,b,typ,ls,sd,rs=CASES[name]
            hashes={z['q'] for o in read(a,typ) for z in o['rows']}
            assert not prior.intersection(hashes);prior.update(hashes)
    quality={title:{ds:simple_score(a,b,ds)for ds in ['ceval','gsm']}for title,a,b in QTESTS}
    from site13 import audit as verify_assignment
    from restarts13 import audit as restarts
    from delay13 import audit as delay
    from sweep13 import audit as sweep
    from holdout13 import audit as holdout
    from variety13 import stability
    replicated=stability()
    jobs={tag:dict(dp=result(tag),tp=one(tag),**(dict(cold=result(tag,'cold'),live=result(tag,paired=True))if tag!='md2'else{}))for tag in ['md2','md4','md8']}
    jobs['md8']['swap']=result('md8',method='rotate')
    routes={k:control(k)for k in ('mixed','skew','affinity','fail')}
    cut={q['event']:q for q in recover()if q['event'] in ('client_close','detect','finish')}
    return dict(restarted=restarts(),client_events=delay(),crossed_lengths=sweep(),length_holdout=holdout(),same_mix=same_mix(),recompiled=verify_recompile(),activation=capture,geometry=picks,rolling=rolling(),fixed_length=fixed,six_initial=total(['direct8'],BASE),six_final=total(['tuned8'],BASE),families=families,
                layout_choice=verify_assignment(),sessions=jobs,scores=quality,retest=replicated,routes=routes,recovery=cut)
if __name__=='__main__':
    value=summary13()
    ref=ROOT/'核算结果.json'
    body=json.dumps(value,ensure_ascii=False,indent=1,allow_nan=False)+'\n'
    if '--record'in sys.argv:ref.write_text(body)
    if ref.exists():
        def same(x,y):
            if type(x)==dict:return x.keys()==y.keys()and all(same(a,y[k]) for k,a in x.items())
            if type(x)==list:return len(x)==len(y) and all(same(a,b)for a,b in zip(x,y))
            if type(x)==float:return math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-9)
            return x==y
        assert same(value,j(ref)),'summary differs'
    if '--json'in sys.argv:print(body)
    else:
        for k,z in value['families'].items():
            print(k,z['tokens'],z['requests'],round(z['a'],2),round(z['b'],2),round(z['gain']*100,2))
        print('OK. Matched serving, kernel, fault, routing and scoring records.')
