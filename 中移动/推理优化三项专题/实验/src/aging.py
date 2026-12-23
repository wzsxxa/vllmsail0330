"""Fixed inputs with fresh cache compartments. Service stability, not a throughput headline."""
import measure as m
import json,sys,time,concurrent.futures as cf,re
def metrics():
    text=m.sess().get(m.base+'/metrics',timeout=15).text
    return {x:float(y)for x,y in re.findall(r'^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting|num_preemptions_total)\{[^\n]*\} ([0-9.eE+-]+)',text,re.M)}
def run(rounds):
    m.boot(sys.argv[1])
    cases=[(b,[m.prom(('sentinel',b,i),128) for i in range(b)])for b in (1,4,8,16)]
    seed=m.sha([(b,[m.sha(p)for p in ps])for b,ps in cases])
    with cf.ThreadPoolExecutor(16)as pool,(m.dest/'sentinel.jsonl').open('x',buffering=1)as f:
        t=m.now()
        for i in range(-1,rounds):
            for b,ps in cases:
                salt=m.sha(('steady',i,b))
                def one(p):
                    try:return m.req(p,128,False,cache_salt=salt)
                    except Exception as e:return dict(error=type(e).__name__)
                before=m.stats()
                mark=m.now();r=list(pool.map(one,ps));s=m.now()-mark
                row=dict(b=b,seed=seed,sec=s,elapsed=m.now()-t,ts=time.time(),rep=i,tps=sum(x.get('n',0)for x in r)/s,
                         rows=r,errors=sum('error'in x for x in r),delta=m.diff(before),gauge=metrics())
                print(json.dumps(row,separators=(',',':')),file=f)
            if not i%5:print(i,round(m.now()-t,1),flush=True)
if __name__=='__main__':run(int(sys.argv[2]))
