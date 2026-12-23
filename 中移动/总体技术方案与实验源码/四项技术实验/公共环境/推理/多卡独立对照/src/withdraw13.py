"""Isolated end-to-end failover and readmission test. Local test services only."""
import os,sys,time,requests,json,concurrent.futures as cf,subprocess,threading
from pathlib import Path
from time import perf_counter as clock
import measure as m
from series import ctl,stop
def exercise(prefix,ports):
    root=Path('raw/fault');root.mkdir(exist_ok=True)
    out=(root/(prefix+'.jsonl')).open('x',buffering=1)
    origin=clock()
    def put(**d):print(json.dumps(dict(t=clock()-origin,**d)),file=out,flush=True)
    tags=[prefix+s for s in 'abc'];host={}
    urls=['http://127.0.0.1:'+str(ports+i)for i in (0,1,1)]
    begin={}
    def launch(r):
        cards='2,3'if r==0 else '14,15'
        tag=tags[r];assert not (Path('raw')/tag).exists()
        begin[r]=clock()
        host[tag]=subprocess.Popen([sys.executable,'src/host.py',tag,cards,'--port',str(ports+(r!=0)),'--cache','mp_1_16_4096_'+cards.split(',')[0]])
        put(event='spawn',target=r,cards=cards)
    def health(r):
        a=clock()
        try:
            v=m.sess().get(urls[r]+'/health',timeout=.4)
            return v.ok,round((clock()-a)*1000,4),v.status_code
        except requests.RequestException as e:return False,round((clock()-a)*1000,4),type(e).__name__
    def wait(r):
        m.boot(tags[r]);m.thread.target=urls[r]
        canary=m.prom('health',128)
        t=clock()
        x=m.req(canary,16,False)
        put(event='warm',target=r,ready=ctl(tags[r])['ready'],age=clock()-begin[r],elapsed=clock()-t,answer=x['a'])
        return x['a']
    try:
        launch(0);launch(1)
        sig=wait(0);assert wait(1)==sig
        import router,parallel13
        parallel13.run(parallel13.argparse.Namespace(tags=','.join(tags[:2]),name='grid',
            set='grid',seed=1,reps=5,chunk=8192,kind='report',keep=False))
        router.bench('new22',tags[:2],['fail','mixed','skew','affinity'])
        # One isolated stream is abandoned after its first 8 or more output tokens.
        # Do not merge the generated prefix with the other replica's stream.
        p=m.prom('interrupted',256);m.thread.target=urls[0];seen=[]
        t=clock()
        with m.post('/v1/completions',dict(prompt=p,stream=True,stream_interval=1,return_token_ids=True,max_tokens=128,temperature=0,ignore_eos=True),True) as resp:
            for line in resp.iter_lines(chunk_size=1):
                if line.startswith(b'data: ')and not line.endswith(b'[DONE]'):
                    for c in json.loads(line[6:])['choices']:seen+=c.get('token_ids')or []
                if len(seen)>=8:break
        assert 8<=len(seen)<128
        put(event='client_close',target=0,seen=len(seen),elapsed=clock()-t,done=False,retries=0)
        def serve(cmd):
            j,r,p,permit_retry=cmd;m.thread.target=urls[r]
            z=clock();tries=[r];error=None;dt=None
            try:v=m.req(p,96,False)
            except requests.exceptions.ConnectionError as err:
                if not permit_retry:raise
                dt=clock()-z;error=type(err).__name__
                m.thread.target=urls[0];tries.append(0);v=m.req(p,96,False)
            return dict(job=j,tries=tries,start=z-origin,end=clock()-origin,error=error,retry=dt,**v)
        allrows=[]
        def batch(name,n,active):
            jobs=[]
            for i in range(8):
                j=n*8+i
                jobs.append((j,active[i%len(active)],m.prom(('migration',n,i),256),name=='stale'and i==0))
            z=clock()
            with cf.ThreadPoolExecutor(max_workers=8)as pool:
                v=list(pool.map(serve,jobs))
            sec=clock()-z
            put(event='batch',condition=name,index=n,sec=sec,n=8*96,tps=8*96/sec,rows=v)
            allrows.extend(v)
        for n in range(4):batch('paired',n,[0,1])
        # Ordinary service withdrawal. Simulate one deliberately delayed routing update.
        z=clock();put(event='withdraw',target=1);(Path('raw')/tags[1]/'STOP').touch()
        probes=[]
        for _ in range(450):
            ok,ms,status=health(1);probes.append((clock()-z,ok,ms,status))
            if not ok and status=='ConnectionError':break
            time.sleep(.20)
        assert not probes[-1][1]and probes[-1][3]=='ConnectionError'
        put(event='detect',target=1,lag=clock()-z,probes=probes)
        batch('stale',4,[1]+[0]*7)
        assert [r['job']for r in allrows if r['error']]==[32]
        stop(tags[1]);launch(2)
        for n in range(5,12):batch('single',n,[0])
        assert wait(2)==sig
        for n in range(12,16):batch('restored',n,[0,2])
        assert sorted(v['job']for v in allrows)==list(range(128))and len({v['q']for v in allrows})==128
        put(event='finish',total=len(allrows),seen=len(seen),retries=sum(len(v['tries'])-1 for v in allrows),completed=sum(v['n']for v in allrows))
    finally:
        out.close()
        for tag,x in host.items():
            if x.poll()is None and (Path('raw')/tag/'runner.json').exists():stop(tag)
if __name__=='__main__':exercise(sys.argv[1],int(sys.argv[2]))
