"""Shared metric definitions. Only positive test replicates; strict input assertions."""
import json,gzip,hashlib,sys,os,time,statistics as st,itertools as it,re,math,collections,random
from pathlib import Path
from functools import lru_cache
from decimal import Decimal
import numpy as np
BASE=Path(os.getenv('T',Path(__file__).resolve().parents[1]))
RAW=BASE/'raw'
def jo(v):return json.loads(Path(v).read_text())
def jsons(p):return list(map(json.loads,Path(p).read_text().splitlines()))
@lru_cache(None)
def rows(t,n):return jsons(RAW/t/(n+'.jsonl'))
def tag(t):return jo(RAW/t/'runner.json')
def config(t):return tag(t)['cmd']
def fmt(v,n=2):return f'{v:.{n}f}'
def pct(v,n=2):return fmt(v*100,n)+'%'
def up(a,b,n=2):return pct(b/a-1,n)
def signed(v,n=2):return ('+'if v>0 else '−'if v<0 else '')+fmt(abs(v),n)
def signedpct(v,n=2):return signed(v*100,n)+'%'
def med(x):return st.median(x)
def avg(x):return st.mean(x)
def quant(x,p):return float(np.quantile(list(x),p))
def ci(a,p=.025):return quant(a,p),quant(a,1-p)
def q90(a):return quant(a,.90)
def q95(a):return quant(a,.95)
def flat(sets):return list(it.chain.from_iterable(sets))
def group(a,f):
    res={}
    for v in a:res.setdefault(f(v),[]).append(v)
    return res
def fields(x,k):return [q[k]for q in x]
def sumf(x,k):return sum(q[k]for q in x)
def mf(x,k):return med(q[k]for q in x)
def delta(a,k):return sum(z['delta'].get(k,0)for z in a)
def selected(tag,kind):
    return [x for x in rows(tag,kind)if x['rep']>=0]
def loadkey(x):
    return x['b'],x.get('s',None),x['n'],x.get('kind','')
def grouped(t,kind='regular'):
    v=group(selected(t,kind),loadkey)
    for k,q in v.items():
        assert len(q)==(8 if kind=='hold'else 5) or kind=='domain',(t,kind,k,len(q))
        assert all(y['rep']==i for i,y in enumerate(q))
        for y in q:
            assert len(y['rows'])==y['b']and all(u['n']==y['n']for u in y['rows'])
            assert abs(y['tps']-y['b']*y['n']/y['sec'])<1e-5
    return list(v.values())
def batch(t,i=0,kind='regular'):return grouped(t,kind)[i]
def speed(t,i=0,kind='regular'):return mf(batch(t,i,kind),'tps')
def speeds(t,kind='regular'):return [mf(g,'tps')for g in grouped(t,kind)]
def rawrows(t,i=0,kind='regular'):return flat(fields(batch(t,i,kind),'rows'))
def tt(t,i=0,kind='regular',metric='ttft'):return mf(rawrows(t,i,kind),metric)
def covered(t,idx=0,kind='regular'):
    a=batch(t,idx,kind)
    return sum(q['b']*q['n']for q in a)
def acceptance(a):
    n=delta(a,'spec_decode_num_drafts_total')
    q=delta(a,'spec_decode_num_draft_tokens_total')
    z=delta(a,'spec_decode_num_accepted_tokens_total')
    pos=[delta(a,'spec_decode_num_accepted_tokens_per_pos_total_'+str(i))for i in range(8)]
    assert z==sum(pos)and z<=q and all(e>=g for e,g in zip(pos,pos[1:])),(n,q,z,pos)
    return dict(steps=int(n),draft=int(q),yes=int(z),pos=[int(r)for r in pos],rate=z/q if q else 0,per=z/n if n else 0,reach=[r/n if n else 0 for r in pos],k=q/n if n else 0)
def accept(t,i=0,kind='regular'):return acceptance(batch(t,i,kind))
def pair(a,b,kind='regular'):
    p=grouped(a,kind);q=grouped(b,kind)
    assert len(p)==len(q)
    return [compare(x,y,kind)for x,y in zip(p,q)]
def compare(x,y,kind):
    xs,ys=(flat(fields(g,'rows'))for g in (x,y))
    assert [(v['q'],v['s'],v['n'])for v in xs]==[(v['q'],v['s'],v['n'])for v in ys]
    assert [loadkey(z)for z in x]==[loadkey(z)for z in y]
    a,b=mf(x,'tps'),mf(y,'tps');pr=[v['tps']/u['tps']-1 for u,v in zip(x,y)]
    return dict(kind=kind,key=loadkey(x[0]),n=len(xs),tokens=sumf(xs,'n'),same=sum(v['a']==w['a']for v,w in zip(xs,ys)),a=a,b=b,gain=b/a-1,rep=pr,low=min(pr),hi=max(pr),a_tt=mf(xs,'ttft'),b_tt=mf(ys,'ttft'),a_tp=mf(xs,'tpot'),b_tp=mf(ys,'tpot'),a_ms=mf(x,'sec')*1000,b_ms=mf(y,'sec')*1000)
def answers(t,ds):
    a=sorted(rows(t,ds),key=lambda x:x['i'])
    assert [z['i'] for z in a]==list(range(1,1+{'ceval':1346,'gsm':1319}[ds])),(t,ds,len(a))
    for r in a:
        expected=r['pred']is not None and(r['gold']==r['pred'] if ds=='ceval'else Decimal(r['gold'])==Decimal(r['pred']))
        assert r['hit']==expected
    return a
def score(t,ds):
    a=answers(t,ds)
    return dict(total=len(a),hit=sumf(a,'hit'),rate=sumf(a,'hit')/len(a),invalid=sum(x['pred']is None for x in a),n=sumf(a,'n'),limit=sum(x['stop']=='length'for x in a))
def shift(a,b,ds):
    p=answers(a,ds);q=answers(b,ds)
    assert [(x['q'],x['s'],x['gold'])for x in p]==[(x['q'],x['s'],x['gold'])for x in q]
    one=sumf(p,'hit');two=sumf(q,'hit')
    x=collections.Counter((z['hit'],y['hit'])for z,y in zip(p,q))
    return dict(total=len(p),a=one,b=two,same=sum(r['a']==s['a'] for r,s in zip(p,q)),equal_pred=sum(r['pred']==s['pred']for r,s in zip(p,q)),lost=x[1,0],fixed=x[0,1],both=x[1,1],wrong=x[0,0],gap=(two-one)/len(p),diff=two-one)
def runner(t):
    d=tag(t);log=(RAW/t/'service.log').read_text(errors='ignore')
    def got(pattern,cast=float,delta=False):
        a=re.findall(pattern,log)
        if not a:return None
        return (sum(map(cast,a))if delta else cast(a[-1]))
    return dict(t=t,ready=d.get('ready'),cards=d['cards'],read=got(r'Loading weights took ([.\d]+) seconds'),
                load=got(r'Model loading took [.\d]+ GiB memory and ([.\d]+) seconds'),memory=got(r'Model loading took ([.\d]+) GiB memory'),
                dynamo=got(r'Dynamo bytecode transform time: ([.\d]+) s'),compile=got(r'Compiling a graph for compile range .* takes ([.\d]+) s'),
                capture=got(r'Graph capturing finished in ([.\d]+) secs',float,True),
                capmem=got(r'Graph capturing finished in [.\d]+ secs, took ([.\d]+) GiB'),
                size=got(r'GPU KV cache size: ([\d,]+) tokens',lambda x:int(x.replace(',',''))),
                block=got(r'Setting attention block size to (\d+) tokens',int),
                concurrency=got(r'Maximum concurrency for [\d,]+ tokens per request: ([.\d]+)x'))
class Ledger:
    def __init__(self,ch):
        self.ch=str(ch);self.output=BASE/'typeset'/self.ch
        self.tables={};self.charts={};self.fields={}
    def f(self,key,v):self.fields[key]=str(v);return v
    def add(self,name,title,widths,headers,body,src=''):
        rows=[[str(x)for x in r]if not isinstance(r,str)else r.split('|')for r in [headers,*list(body)]]
        if isinstance(widths,str):widths=list(map(float,widths.split()))
        assert name not in self.tables,(name,'duplicate')
        assert all(len(row)==len(widths)for row in rows),(name,rows)
        assert len(rows)>=2
        self.tables[name]=dict(title=title,widths=widths,rows=rows,source=src)
    def save(self):
        data=dict(chapter=self.ch,fields=self.fields,tables=self.tables,charts=self.charts)
        data=json.loads(json.dumps(data,default=lambda u:u.item()),parse_constant=lambda _:None)
        (self.output/'ledger.json').write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False))
        print(self.ch,len(self.tables),'tables',len(self.charts),'charts',len(self.fields),'fields')
