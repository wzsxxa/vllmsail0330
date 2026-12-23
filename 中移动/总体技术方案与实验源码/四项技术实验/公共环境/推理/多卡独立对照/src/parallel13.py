"""Closed batches through one or more vLLM servers. Time all output events and HTTP close.
A row records every request's input and output digests and server counter deltas.
"""
import argparse,concurrent.futures as cf,json,os,sys,time,threading,random,statistics,math
from pathlib import Path
import measure as m
BASE=[(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)]
GRID=BASE+[(16,128,128),(32,128,128),(32,128,512),(32,512,128),(32,1024,64),(32,384,256),(64,128,128)]
CHECK=[(1,128,128),(8,128,128),(16,128,128),(32,128,128),(32,128,512),(32,512,128),(32,1024,64),(32,384,256),(64,128,128)]
def configs(tags):
    hosts=[]
    for tag in tags:
        m.boot(tag)
        assert '--speculative-config' not in m.meta['cmd']
        hosts.append((m.base,m.meta))
    cards=sum([q['cards']for _,q in hosts],[])
    assert len(cards)==len(set(cards)) and all(d['checkpoint']==hosts[0][1]['checkpoint'] for _,d in hosts)
    m.boot(tags[0])
    return hosts
def stats(hosts):
    a=[]
    for url,_ in hosts:
        m.thread.target=url
        a.append(m.stats())
    m.thread.target=hosts[0][0];return a
def diff(hosts,before,n):
    for j in range(10):
        delta=[{k:r[k]-p.get(k,0) for k in r} for r,p in zip(stats(hosts),before)]
        if sum(q.get('request_success_total',0) for q in delta)==n:break
        time.sleep(.07)
    return delta
def query(url,request,origin,source=0,unit=8192,keep=False):
    m.thread.target=url
    idx,replica,p,n,salt=request
    b=dict(prompt=p,stream=True,stream_interval=1,return_token_ids=True,max_tokens=n,temperature=0,ignore_eos=True,cache_salt=salt)
    ev=[];ids=[];start=m.now()
    with m.post('/v1/completions',b,True) as r:
        for line in r.iter_lines(chunk_size=unit):
            if not line.startswith(b'data: ') or line.endswith(b'[DONE]'):continue
            t=m.now()
            for c in json.loads(line[6:])['choices']:
                new=c.get('token_ids') or []
                if new:ids.extend(new);ev.append(t)
    end=m.now()
    assert len(ids)==n,(len(ids),n)
    z=dict(i=idx,server=replica,s=len(p),n=n,q=m.sha(p),a=m.sha(ids),begin=start-origin,first=ev[0]-origin,last=ev[-1]-origin,end=end-origin,
           ttft=1000*(ev[0]-start),tpot=1000*(ev[-1]-ev[0])/max(1,n-1),e2e=1000*(end-start),events=len(ev))
    if keep:z.update(ids=ids,times=[round((t-start)*1000,4)for t in ev])
    return z
def batch(pool,hosts,requests,unit,keep=False):
    b=len(requests);before=stats(hosts);ts=time.time()
    start=m.now()
    futures=[pool.submit(query,hosts[j[1]][0],j,start,0,unit,keep) for j in requests]
    rows=[u.result()for u in futures];sec=m.now()-start
    delta=diff(hosts,before,b)
    n=sum(z['n']for z in rows)
    return dict(sec=sec,ts=ts,tps=n/sec,tokens=n,b=b,rows=rows,delta=delta)
def run(o):
    tags=o.tags.split(',');hosts=configs(tags);loads=dict(base=BASE,grid=GRID,check=CHECK,short=[BASE[0],BASE[4]],dense=[(x,128,128)for x in (1,4,8,16,32,64)],pulse=[(32,128,128),(32,128,512),(32,512,128),(32,384,256)])[o.set]
    path=Path('raw',tags[0],o.name+'.jsonl')
    with cf.ThreadPoolExecutor(64) as pool,path.open('x',buffering=1) as file:
        if o.seed!=1:
            loads=loads[:];random.Random(o.seed*836).shuffle(loads)
        for b,s,n in loads:
            for rep in range(-1,o.reps):
                key=('parallel',o.seed,b,s,n,rep)
                q=[(i,(i+rep)%len(tags),m.prom((*key,i),s,o.kind),n,m.sha((key,i)))for i in range(b)]
                obj=batch(pool,hosts,q,o.chunk,o.keep)
                obj.update(rep=rep,seed=o.seed,s=s,n=n,tags=tags,kind=o.kind,chunk=o.chunk)
                print(json.dumps(obj,separators=(',',':')),file=file)
                print(o.name,tags[0],b,s,n,rep,round(obj['tps'],2),int(sum(v.get('prefix_cache_hits_total',0)for v in obj['delta'])),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tags');a.add_argument('name');a.add_argument('--set',default='grid')
    a.add_argument('--reps',type=int,default=5);a.add_argument('--seed',type=int,default=1)
    a.add_argument('--chunk',type=int,default=8192);a.add_argument('--keep',action='store_true');a.add_argument('--kind',default='report')
    run(a.parse_args())
