"""Test the capacity knee with the same BF16 six-stage pipeline and finite per-request context."""
import concurrent.futures as futures
import json,sys,time,requests,statistics,threading
import measure as m
from buffer import buffered
from aging import metrics
def test(tag):
    requests.Response.iter_lines=buffered
    m.boot(tag)
    assert m.meta['cards']==list(range(4,10)) and m.meta['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    def wait_counts(start,out,finished):
        while not finished.wait(.25):
            try:g=metrics()
            except Exception as e:g={'error':type(e).__name__}
            out.append([round(m.now()-start,4),g])
    with (m.dest/'pressure.jsonl').open('x',buffering=1)as f,futures.ThreadPoolExecutor(17)as pool:
        for k,order in [(-1,[12]),(0,[12,13,16]),(1,[13,16,12]),(2,[16,12,13])]:
            for b in order:
                size=7808 if k!=-1 else 2048
                gen=384 if k!=-1 else 64
                salt=m.sha(('pipeline',k,b))
                prompts=[m.prom(('pp6',k,b,j),size)for j in range(b)]
                before=m.stats()
                finished=threading.Event();records=[]
                base=m.now()
                meter=pool.submit(wait_counts,base,records,finished)
                def one(p):
                    offset=m.now()-base
                    data=m.req(p,gen,cache_salt=salt)
                    return dict(data,offset=offset,done=m.now()-base)
                start=m.now()
                try:
                    items=list(pool.map(one,prompts))
                    elapsed=m.now()-start
                finally:
                    finished.set()
                    meter.result()
                out=dict(tag=tag,run='pressure',b=b,s=size,n=gen,kind='report',rep=k,ts=time.time(),sec=elapsed,tps=b*gen/elapsed,rows=items,delta=m.diff(before),
                         salt=salt,origin=start-base,gauges=records)
                print(json.dumps(out,separators=(',',':')),file=f)
                print(k,b,round(elapsed,2),round(statistics.median(x['ttft']for x in items),2),
                      out['delta'].get('num_preemptions_total'),max((g.get('num_requests_running',0)for t,g in records),default=0),flush=True)
if __name__=='__main__':test(sys.argv[1])
