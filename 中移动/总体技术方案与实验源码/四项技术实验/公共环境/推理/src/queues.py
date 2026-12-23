"""Compare wave barriers, continuous admission and actual server priority scheduling."""
import measure as m
import sys,os,time,threading,concurrent.futures as cf,json,statistics as st
from pathlib import Path
def inputs(exp,rep):
    if exp=='burst':
        # Each wave has one long continuation and three shorter answers.
        prof=[(512,160),(256,32),(384,48),(256,24)]*4
        return [(j,0.,s,n,0,'batch')for j,(s,n)in enumerate(prof)]
    if exp=='prefill':
        prof=[(6144,80)]*4+[(256,24)]*4+[(768,64)]*4
    else:
        prof=[(1024,160)]*4+[(512,96)]*4+[(256,24)]*4+[(384,64)]*4
    return [(j,j*.038,s,n,-5 if n==24 else 0,'urgent'if n==24 else 'normal')for j,(s,n)in enumerate(prof)]
def execute(exp,mode,rep,pool):
    spec=inputs(exp,rep)
    prompts=[m.prom(('admission',exp,rep,j),s)for j,at,s,n,cls,c in spec]
    salt=m.sha((m.tag0,exp,mode,rep));before=m.stats()
    rows=[];meta=m.meta
    def one(t):
        j,at,s,n,cls,c=t
        deadline=start+at
        if deadline>m.now():time.sleep(max(0,deadline-m.now()))
        submit=m.now()
        y=m.req(prompts[j],n,False,priority=cls if mode=='priority'else 0,cache_salt=salt)
        return dict(j=j,at=at,submit=submit-start,done=m.now()-start,queue_ms=(submit-deadline)*1000,
                    first_ms=y['ttft']+(submit-deadline)*1000,category=c,**y)
    start=m.now()
    if mode=='barrier':
        for j in range(0,len(spec),4):rows+=list(pool.map(one,spec[j:j+4]))
    else:rows=list(pool.map(one,spec))
    sec=m.now()-start
    return dict(tag=m.tag0,ts=time.time(),rep=rep,test=exp,mode=mode,sec=sec,tps=sum(x[3]for x in spec)/sec,
                rows=rows,delta=m.diff(before))
def bench(tag,typ):
    m.boot(tag)
    with (m.dest/'admission.jsonl').open('x',buffering=1)as f,cf.ThreadPoolExecutor(max_workers=20)as pool:
        for exp in ['burst','decode','prefill']:
            modes=['barrier','continuous']if exp=='burst'else[typ]
            for rep in range(-1,5):
                for mode in (modes if rep%2==0 else modes[::-1]):
                    row=execute(exp,mode,rep,pool)
                    elapsed=[x['first_ms']for x in row['rows']if x['category']in ('urgent','batch')]
                    print(m.tag0,exp,mode,rep,round(row['tps'],2),round(st.median(elapsed)),row['delta'].get('num_preemptions_total'),flush=True)
                    print(json.dumps(row,separators=(',',':')),file=f)
if __name__=='__main__':bench(*sys.argv[1:])
