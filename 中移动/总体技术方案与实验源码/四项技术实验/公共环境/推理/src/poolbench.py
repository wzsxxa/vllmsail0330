"""Prefix reuse, session isolation, eviction and concurrent block allocation under a fixed byte budget."""
import measure as m
import json,sys,time,concurrent.futures as cf,random,hashlib
from pathlib import Path
def exercise(name,rep,base,b,s,n,tenant='A',index=0):
    scopes=[tenant if name!='fork'else 'A'for i in range(b)]
    prompts=[]
    for j in range(b):
        p=m.prom(('pool',rep,base,j if name not in ['fork','rewrite','other','recall']else 0),s,'report')
        if name=='fork':p[-29:-26]=[220,31+j,229]
        if name=='rewrite':p[s//2]=20000+j
        prompts.append(p)
    with cf.ThreadPoolExecutor(max_workers=12)as ex:
        def one(i):
            req=f'pg{rep:02}_{index:02}_{i:02}'
            start=m.now()
            v=m.req(prompts[i],n,False,cache_salt=m.sha(('unit',scopes[i])),request_id=req)
            return dict(**v,req=req,tenant=scopes[i],started=start-a,finished=m.now()-a)
        before=m.stats();a=m.now()
        rows=list(ex.map(one,range(b)))
        sec=m.now()-a
        answer=dict(rep=rep,case=name,base=base,s=s,n=n,b=b,index=index,sec=sec,delta=m.diff(before),rows=rows,ts=time.time())
    print(name,rep,b,s,round(sec,2),answer['delta'].get('prefix_cache_hits_total'),answer['delta'].get('num_preemptions_total'),flush=True)
    return answer
def main():
    m.boot(sys.argv[1])
    tests=[('first',1,1,6800,16),('recall',1,1,6800,16),('other',1,1,6800,16,'B'),('recall',1,1,6800,16),('fork',1,3,6800,32),
           ('rewrite',1,1,6800,16),('flood',2,6,3640,48),('recall',1,1,6800,16),('domino',3,5,3030,176),('recall',1,1,6800,16)]
    with (m.dest/'pool.jsonl').open('x',buffering=1)as out:
        for rep in range(3):
            for j,test in enumerate(tests):
                n,*pars=test
                row=exercise(n,rep,*pars,index=j)
                print(json.dumps(row,separators=(',',':')),file=out)
if __name__=='__main__':main()
