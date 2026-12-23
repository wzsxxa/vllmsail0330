"""Replay the 33 contested requests under four schedules without sharing prefixes.
All groups use an intentionally new namespace to prevent reuse between schedules.
"""
import measure as m
import json,sys,time,concurrent.futures as cf,random,threading
from pathlib import Path
def batch(rep,index,shape,order):
    base,b,s,n={6:(2,6,3640,48),8:(3,5,3030,176)}[index]
    ps=[m.prom(('pool',rep,base,j),s,'report') for j in range(b)]
    pos=list(range(b))
    if shape in ('oneR','groupR'):pos.reverse()
    width=1 if shape.startswith('one') else b
    def one(j):
        req=f'rp{rep}_{index}_{shape}_{j}'
        if width>1:
            target=a+pos.index(j)*.055
            time.sleep(max(0,target-m.now()))
        start=m.now()
        v=m.req(ps[j],n,True,cache_salt=m.sha(('ordered',rep,index,shape)),request_id=req)
        return dict(**v,req=req,j=j,beg=start-a,end=m.now()-a)
    before=m.stats()
    with cf.ThreadPoolExecutor(max_workers=width)as ex:
        a=m.now(); sequence=list(ex.map(one,pos)); elapsed=m.now()-a
    assert all(q['n']==n for q in sequence)and [q['j']for q in sequence]==pos
    dif=m.diff(before)
    assert dif['request_success_total']==b and dif.get('prefix_cache_hits_total',0)==0
    print(rep,index,shape,round(elapsed,2),dif.get('num_preemptions_total',0),flush=True)
    return dict(rep=rep,index=index,b=b,s=s,n=n,shape=shape,order=order,sec=elapsed,delta=dif,rows=sorted(sequence,key=lambda x:x['j']))
def main(tag):
    m.boot(tag)
    with (m.dest/'replay.jsonl').open('x',buffering=1)as f:
        for rep in range(3):
            for idx in ([6,8]if rep%2==0 else [8,6]):
                kinds=['one','oneR','group','groupR']
                random.Random(54039+rep*13+idx).shuffle(kinds)
                for k,shape in enumerate(kinds):
                    print(json.dumps(batch(rep,idx,shape,k),separators=(',',':')),file=f)
if __name__=='__main__':main(sys.argv[1])
