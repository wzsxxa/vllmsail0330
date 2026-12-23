"""Counterfactual session transcripts, branch reuse and block-boundary sensitivity."""
import measure as m
import json,sys,time,random,hashlib,statistics as st,string,concurrent.futures as cf
from pathlib import Path
def ask(p):
    before=m.stats();start=m.now()
    r=m.post('/v1/completions',dict(prompt=p,return_token_ids=True,temperature=0,max_tokens=12)).json()
    tok=r['choices'][0]
    return dict(elapsed=m.now()-start,delta=m.diff(before),s=len(p),n=len(tok['token_ids']),q=m.sha(p),a=m.sha(tok['token_ids']),answer=tok['text'].strip(),usage=r['usage'])
def bill(ticket,n,i,seed):
    rng=random.Random(seed+n*101003+i*701)
    keys=rng.sample(range(10000,99999),n);values=rng.sample(range(100000,999999),n+2)
    rows=[f'{keys[k]} | {rng.choice(["海棠","和平","大桥","西苑","白山","南岗","工农","财经"])} | {values[k]}'for k in range(n)]
    pre=f'会话 {seed}-{n}-{i} 答案只能是六位数字，不得解释。每行依次是工单号、站点和处理码。\n'
    def p(bind,k):return m.chatid(pre+'\n'.join(bind)+f'\n工单号为 {keys[k]} 的处理码是多少？')
    for turn,loc in enumerate([5,50,95]):
        z=(n-1)*loc//100
        yield ('lookup',turn,loc,p(rows,z),str(values[z]))
    # Change one entry. A stale match at the same ticket would return the old six digits.
    z=(n-1)*50//100
    other=rows.copy();other[z]=other[z].replace(str(values[z]),str(values[-1]))
    yield ('change',3,50,p(other,z),str(values[-1]))
    yield ('return',4,50,p(rows,z),str(values[z]))
def search(out,seed):
    for n in [160,480,960,1800]:
        for sid in range(4):
            hist=[]
            for kind,turn,pos,p,answer in bill(0,n,sid,seed):
                l=max((next((k for k,(a,b)in enumerate(zip(p,q))if a!=b),min(len(p),len(q))) for q in hist),default=0)
                item=ask(p);item.update(lines=n,session=sid,seed=seed,kind=kind,turn=turn,pos=pos,hit=item['answer']==answer,gold=answer,shared=l)
                print(json.dumps(item,separators=(',',':')),file=out);hist.append(p)
                print(n,sid,turn,item['s'],item['hit'],int(item['delta'].get('prefix_cache_hits_total',0)),round(item['elapsed'],3),flush=True)
def prefix(out,seed):
    for size in [512,784,1568,3072,4096,8192,16384,32768]:
        for rep in range(3):
            p=m.prom(('prefix',size,rep,seed),size,'report')
            for kind,at in [('cold',0),('tail',size-1),('same',size),('mid',size//2),('first',16)]:
                u=p[:]
                if kind not in ['cold','same']:u[at]=1000+rep
                before=m.stats();a=m.now()
                r=m.req(u,32,False);v=m.now()-a
                r.update(test=kind,seed=seed,rep=rep,s=size,at=at,delta=m.diff(before),wall=v)
                print(json.dumps(r,separators=(',',':')),file=out)
                print(kind,size,rep,round(r['ttft'],2),r['delta'].get('prefix_cache_hits_total'),flush=True)
if __name__=='__main__':
    m.boot(sys.argv[1])
    for key in sys.argv[2:]:
        with (m.dest/(key+'.jsonl')).open('x',buffering=1)as f:dict(search=search,prefix=prefix)[key](f,313)
