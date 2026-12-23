"""Check repeatability separately from timing. Natural arrival order is not forced on worker threads."""
import json,sys,requests,time
import concurrent.futures as futures
from pathlib import Path
import measure as m
from buffer import buffered

def run(tag):
    requests.Response.iter_lines=buffered
    m.boot(tag)
    assert m.meta['cards']==[4,5,6,7,8,9]
    assert m.meta['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    trials=Path('raw/load6orig/pressure.jsonl')
    first,=[x for x in map(json.loads,trials.read_bytes().splitlines())if x['rep']==0 and x['b']==16]
    prompts=[m.prom(('pp6',0,16,j),7808)for j in range(16)]
    assert [m.sha(p) for p in prompts]==[x['q']for x in first['rows']]
    a=list(range(16))
    # Same client order both times, then a completely serialized pass, then reverse and restore order.
    sequence=[('forward1',a),('forward2',a)]
    sequence.extend([('single',[i])for i in a])
    sequence.extend([('reverse',a[::-1]),('forward3',a)])
    with (m.dest/'order235.jsonl').open('x',buffering=1)as f,futures.ThreadPoolExecutor(16)as pool:
        m.req(m.prom(('check-replay',0),2048),64,cache_salt=m.sha('check-replay'))
        for k,(mode,ids)in enumerate(sequence):
            before=m.stats()
            salt=m.sha(('retest-pipeline',k))
            base=m.now()
            def one(ix):
                offset=m.now()-base
                out=m.req(prompts[ix],384,cache_salt=salt)
                return dict(out,offset=offset,done=m.now()-base,index=ix)
            results=list(pool.map(one,ids))
            elapsed=m.now()-base
            delta=m.diff(before)
            assert delta['request_success_total']==len(results)
            assert delta.get('prefix_cache_hits_total',0)==0
            print(json.dumps(dict(mode=mode,idx=k,b=len(ids),s=7808,n=384,ts=time.time(),sec=elapsed,
                 delta=delta,salt=salt,rows=results),separators=(',',':')),file=f)
            print(tag,k,mode,len(results),round(elapsed,3),delta.get('num_preemptions_total'),flush=True)
if __name__=='__main__':run(sys.argv[1])
