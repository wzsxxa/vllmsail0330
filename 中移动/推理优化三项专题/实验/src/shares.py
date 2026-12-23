"""A reproducible short-request flood. All modes see the same arrivals; end-to-end time includes waiting at the gateway."""
import math,sys,time,concurrent.futures as cf,random,json
import measure as m
def workload(rep):
    # Four running requests, four ordinary queued, then an urgent train.
    normal=[('normal',512,96)]*8
    high=[('urgent',192,24)]*32
    return [dict(i=i,at=i*.045,t=kind,x=m.prom(('quota',rep,i),s),n=n)for i,(kind,s,n)in enumerate(normal+high)]
def execute(jobs,rep,mode,workers):
    allq=jobs.copy();q=[];done=[];active={};last=0
    quota=int(mode[1:]) if mode.startswith("q")and mode!="quota"else 3;cap=4
    def call(j,prio):
        actual=m.now()-start
        y=m.req(j['x'],j['n'],False,priority=prio,cache_salt=m.sha(('quota',rep,mode)))
        end=m.now()-start
        return dict(i=j['i'],at=j['at'],category=j['t'],pri=prio,submit=actual,end=end,front_ms=(actual-j['at'])*1000,
             first_ms=(actual-j['at'])*1000+y['ttft'],full_ms=(end-j['at'])*1000,**y)
    before=m.stats();start=m.now()
    while allq or q or active:
        elapsed=m.now()-start
        while allq and allq[0]['at']<=elapsed:
            q.append(allq.pop(0))
        while q and len(active)<(40 if mode=='engine'else cap):
            idx=0
            if mode in ('urgent','quota') or mode.startswith('q'):
                a=next((i for i,z in enumerate(q)if z['t']=='urgent'),None)
                b=next((i for i,z in enumerate(q)if z['t']=='normal'),None)
                if b is None:idx=a
                elif a is not None:idx=b if mode.startswith('q') and last>=quota else a
            j=q.pop(idx)
            last=last+1 if j['t']=='urgent' else 0
            pri=-5 if mode=='engine'and j['t']=='urgent'else 0
            active[workers.submit(call,j,pri)]=j['i']
        timeout=max(0.,allq[0]['at']-(m.now()-start))if allq else 60.
        if active:
            ready,_=cf.wait(active,timeout=timeout,return_when=cf.FIRST_COMPLETED)
            for f in ready:
                done.append(f.result());active.pop(f)
        elif allq:time.sleep(timeout)
    sec=m.now()-start
    done.sort(key=lambda z:z['i'])
    assert [x['i']for x in done]==list(range(len(jobs)))and all(x['n']==j['n']and x['q']==m.sha(j['x'])for j,x in zip(jobs,done))
    return dict(mode=mode,rep=rep,sec=sec,tps=sum(x['n']for x in jobs)/sec,rows=done,delta=m.diff(before))
if __name__=='__main__':
    m.boot(sys.argv[1]);modes=['q3','q7','q11','urgent']
    with cf.ThreadPoolExecutor(40)as workers,(m.dest/'shares.jsonl').open('x',buffering=1)as fp:
        for rep in range(-1,5):
            jobs=workload(rep)
            for mode in modes[rep%4:]+modes[:rep%4]:
                x=execute(jobs,rep,mode,workers)
                print(json.dumps(x,separators=(',',':')),file=fp)
                print(rep,mode,x['tps'],x['delta'].get('num_preemptions_total'),flush=True)
