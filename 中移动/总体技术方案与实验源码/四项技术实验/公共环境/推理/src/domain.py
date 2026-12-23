"""Counterbalance batch sizes at fixed lengths, new task IDs for all held-out service requests."""
import measure as m
import json,sys,concurrent.futures as cf,time
from teacher import question
from pathlib import Path
def run():
    m.boot(sys.argv[1])
    with (m.dest/'domain.jsonl').open('x',buffering=1)as f,cf.ThreadPoolExecutor(max_workers=16)as pool:
        for b,num in [(1,40),(8,8)]:
            for j in range(-1,num):
                ids=[4096+b*1024+b*j+i for i in range(b)]
                ps=[m.chatid(question(i))for i in ids]
                before=m.stats();start=m.now()
                rows=list(pool.map(lambda p:m.req(p,160),ps))
                sec=m.now()-start
                result=dict(tag=m.tag0,run='domain',ts=time.time(),b=b,rep=j,ids=ids,n=160,sec=sec,tps=b*160/sec,rows=rows,delta=m.diff(before))
                print(json.dumps(result,separators=(',',':')),file=f)
                print(m.tag0,b,j,round(result['tps'],3),flush=True)
if __name__=='__main__':run()
