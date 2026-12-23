"""Paired replica scheduling experiments with real vLLM servers. Local connections only.
No source document, generation request or actual service state is shared across tenants.
"""
import math,requests,threading,random,itertools,concurrent.futures as cf,os,json,sys,time
import measure as m
from pathlib import Path
class Pool:
    def __init__(self,tags):
        self.tags=tags;self.urls=[];self.cardmap={}
        for tag in tags:
            v=json.loads(Path(f'raw/{tag}/runner.json').read_text())
            assert 'ready'in v and 'rc'not in v
            self.urls.append('http://127.0.0.1:'+str(v['port']));self.cardmap[tag]=v['cards']
        cards=sum(self.cardmap.values(),[])
        assert len(set(cards))==len(cards)
        self.workers=cf.ThreadPoolExecutor(max_workers=32)
    def counts(self):
        res=[]
        for entry in self.urls:
            m.thread.target=entry;res.append(m.stats())
        m.thread.target=self.urls[0];return res
    def run(self,jobs,mode,cap,scope,fail=None):
        # Capacity and costs refer to declared budgets. No future observed latency is used.
        size=len(self.tags);pend=[0]*size;cost=[0.]*size;queue=list(jobs);last={};rr=0
        copied={};obs=[];faults=[];active={};before=self.counts()
        disabled=set()
        def serve(j,p,target,broken):
            m.thread.target='http://127.0.0.1:1' if broken else self.urls[target]
            a=m.now()
            try:
                row=m.req(p,j['n'],False,cache_salt=scope)
                return {**j,'target':target,'begin':a-start,'done':m.now()-start,**row}
            except requests.exceptions.ConnectionError:
                return None
        start=m.now()
        while active or queue:
            while queue and len(active)<cap:
                # Within a session a new turn is eligible only after its preceding reply.
                k=next((i for i,v in enumerate(queue)if last.get(v[0]['session'],-1)+1==v[0]['turn']),None)
                if k is None:break
                j,p=queue.pop(k);sid=j['session']
                good=[i for i in range(size)if i not in disabled]
                assert good,'no healthy endpoints'
                expected=j['n']+len(p)/16.
                if mode=='rr':
                    target=next((rr+i)%size for i in range(size)if (rr+i)%size in good);rr=target+1
                elif mode=='least':target=min(good,key=lambda i:(pend[i],(i-rr)%size));rr=target+1
                elif mode=='cost':target=min(good,key=lambda i:(cost[i],pend[i],i))
                elif mode=='sticky':
                    owner=copied.get(sid)
                    target=min(good,key=lambda i:(cost[i]+(0 if i==owner else len(p)/10.),pend[i],i))
                else:raise ValueError(mode)
                j=dict(j,at_submit=pend[target],estimate=cost[target],same_host=copied.get(sid)==target)
                cost[target]+=expected;pend[target]+=1
                failed=(fail is not None and target==fail and len(obs)>=5)
                fut=self.workers.submit(serve,j,p,target,failed)
                active[fut]=(target,expected,j,p,failed)
            assert active
            done,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
            for fut in sorted(done,key=lambda x:active[x][2]['request']):
                r,e,j,p,failed=active.pop(fut);pend[r]-=1;cost[r]-=e
                row=fut.result()
                if row is None:
                    if not failed: raise RuntimeError('unplanned connection error')
                    faults.append(dict(when=m.now()-start,replica=r,request=j['request'],kind='connection_refused_before_request'))
                    disabled.add(r);queue.insert(0,(j,p))
                else:
                    obs.append(row);last[j['session']]=j['turn'];copied[j['session']]=r
        elapsed=m.now()-start;after=self.counts()
        delta=[{k:v-prev.get(k,0)for k,v in cur.items()}for prev,cur in zip(before,after)]
        assert sorted(v['request']for v in obs)==list(range(len(jobs)))
        return dict(servers=self.tags,devices=self.cardmap,mode=mode,cap=cap,ts=time.time(),sec=elapsed,
                    n=sum(r['n']for r in obs),tps=sum(r['n']for r in obs)/elapsed,rows=obs,delta=delta,faults=faults)

def work(typ,rep,b):
    rng=random.Random(538380+rep)
    if typ in ('mixed','skew','fail'):
        prof=[(384,192),(128,32),(512,128),(256,48),(384,256),(128,64),(512,160),(256,32)]*3
        if typ!='skew':rng.shuffle(prof)
        return [(dict(request=i,session=i,turn=0,n=n),m.prom(('jobs',typ,rep,i),s,'report'))for i,(s,n)in enumerate(prof)]
    if typ=='affinity':
        bases=[]
        for i in range(8):
            s=[3456,4096,5120,6400][i%4];bases.append(m.prom(('affinity',rep,i),s))
        jobs=[]
        for turn in range(4):
            ids=list(range(8));rng.shuffle(ids)
            for i in ids:
                p=bases[i][:]
                p[-22:-19]=[340,1020+i,360+turn]
                jobs.append((dict(request=len(jobs),session=i,turn=turn,n=48),p))
        return jobs
    if typ=='steady':
        return [(dict(request=i,session=i,turn=0,n=128),m.prom(('regular',0,b,128,'report',rep,i),128))for i in range(b)]
    raise KeyError(typ)

def bench(name,tags,parts):
    m.boot(tags[0]);pool=Pool(tags)
    root=Path('raw/routes');root.mkdir(exist_ok=True)
    for typ in parts:
        caps=[1,4,8,16,32]if typ=='steady'else[8]
        modes=(['rr'] if len(tags)==1 or typ in ('steady','fail') else ['rr','least','cost','sticky']if typ=='affinity'else['rr','least','cost'])
        with (root/(name+'_'+typ+'.jsonl')).open('x',buffering=1)as out:
            for b in caps:
                for rep in range(-1,5):
                    jobs=work(typ,rep,b)
                    order=modes[rep%len(modes):]+modes[:rep%len(modes)]
                    for mode in order:
                        sc=m.sha((name,typ,b,rep,mode))
                        row=pool.run(jobs,mode,b,sc,fail=(rep%len(tags)) if typ=='fail'else None)
                        row.update(rep=rep,test=typ,scope=sc)
                        print(json.dumps(row,separators=(',',':')),file=out)
                        print(name,typ,b,rep,mode,round(row['tps'],2),len(row['faults']),[x.get('prefix_cache_hits_total')for x in row['delta']],flush=True)
    pool.workers.shutdown()
if __name__=='__main__':bench(sys.argv[1],sys.argv[2].split(','),sys.argv[3:])
