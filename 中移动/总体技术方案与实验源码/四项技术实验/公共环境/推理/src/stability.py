"""Serial waves of heterogeneous requests on one dedicated server. Log all errors."""
from pathlib import Path
import json,os,statistics as st,sys,time,concurrent.futures as cf
import measure as m
def run(tag,rounds):
    m.boot(tag)
    jobs=[(1,128,128,'report'),(4,512,96,'code'),(8,128,128,'report'),(16,384,64,'math'),
          (4,128,128,'report'),(8,512,96,'json'),(1,2048,64,'report'),(16,128,128,'report')]
    with (m.dest/'soak.jsonl').open('x',buffering=1)as f,cf.ThreadPoolExecutor(16)as pool:
        def one(data):
            p,n=data
            try:return m.req(p,n,False)
            except Exception as e:return dict(error=type(e).__name__)
        start=m.now()
        for rep in range(-1,rounds):
            for idx,(b,s,n,kind)in enumerate(jobs):
                ps=[m.prom(('soak',rep,idx,i),s,kind)for i in range(b)]
                before=m.stats();a=m.now()
                rows=list(pool.map(one,[(p,n)for p in ps]))
                dt=m.now()-a
                out=dict(idx=idx,b=b,s=s,n=n,kind=kind,rep=rep,ts=time.time(),elapsed=m.now()-start,
                    sec=dt,tps=sum(r.get('n',0)for r in rows)/dt,rows=rows,errors=sum('error'in r for r in rows),delta=m.diff(before))
                print(json.dumps(out,separators=(',',':')),file=f)
            print(tag,rep,round(m.now()-start),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2])if len(sys.argv)>2 else 32)
