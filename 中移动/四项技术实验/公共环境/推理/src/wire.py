"""Paired reads of the same token-id SSE data. Count line sizes, echo IDs, elapsed CPU and service histograms separately."""
import sys,time,concurrent.futures as cf,measure as m,requests,json,os
import sessions,threading,socket
def archive():
    t=m.sess().get(m.base+'/metrics',timeout=15).text
    metrics={}
    for l in t.splitlines():
        if not l.startswith('vllm:'):continue
        key=l[5:].split('{')[0]
        if not key.endswith('_sum'):continue
        if any(w in key for w in ['prefill','first_token','request_decode','e2e_request','inter_token','request_queue']):metrics[key]=float(l.split()[-1])
    return metrics
def read(p,n,chunk,group):
    before=archive();base=m.stats();t0=m.now()
    obj=dict(prompt=p,stream=True,stream_interval=1,return_token_ids=True,max_tokens=n,temperature=0,ignore_eos=True,cache_salt=m.sha(group))
    events=[];sizes=[];tokens=[];hdr=[];echo=0;start=m.now();cpu=time.thread_time()
    with m.post('/v1/completions',obj,True)as resp:
        open_t=m.now()-start
        assert resp.headers.get('Transfer-Encoding')=='chunked'
        for line in resp.iter_lines(chunk_size=chunk):
            stamp=m.now()-start
            if not line.startswith(b'data: ')or line.endswith(b'[DONE]'):continue
            data=json.loads(line[6:]);sizes.append(len(line))
            for c in data['choices']:
                new=c.get('token_ids')or[]
                if new:
                    events.append([len(new),stamp,time.thread_time()-cpu])
                    tokens.extend(new)
            for place in [data,*data['choices']]:
                if place.get('prompt_token_ids'):
                    assert p==place['prompt_token_ids']
                    echo+=len(p)
    end=m.now()-start;cpuend=time.thread_time()-cpu
    assert len(tokens)==n
    delta=m.diff(base);dt={k:v-before.get(k,0.)for k,v in archive().items()}
    assert not delta.get('prefix_cache_hits_total',0)
    return dict(q=m.sha(p),a=m.sha(tokens),chunk=chunk,s=len(p),n=n,echo=echo,open=open_t,ttft=events[0][1],elapsed=end,cpu=cpuend,events=events,sizes=sizes,delta=delta,metrics=dt)
def contrast():
    with (m.dest/'wire.jsonl').open('x',buffering=1)as f:
        for s in (128,2048,8192,16384,32768):
            for i in range(-1,4):
                p=m.prom(('wire',s,i),s)
                for k in ([1,8192]if i%2==0 else [8192,1]):
                    x=read(p,64,k,('wire',s,i,k))
                    print(json.dumps(dict(x,rep=i),separators=(',',':')),file=f)
                    print(s,i,k,x['sizes'][0],x['echo'],round(x['ttft'],3),round(x['elapsed'],3),round(x['cpu'],3),flush=True)
def serve():
    # other tests explicitly opt in. No global changes to the installed environment.
    old=requests.Response.iter_lines
    def buffered(self,chunk_size=512,**kw):
        return old(self,chunk_size=8192,**kw)
    requests.Response.iter_lines=buffered
    m.speed('context',[(1,s,64,'report') for s in (512,2048,4096,8192,16384,32768)])
    with (m.dest/'prefix.jsonl').open('x',buffering=1)as fp:sessions.prefix(fp,313)
if __name__=='__main__':
    m.boot(sys.argv[1])
    if 'compare'in sys.argv:contrast()
    if 'context'in sys.argv:serve()
