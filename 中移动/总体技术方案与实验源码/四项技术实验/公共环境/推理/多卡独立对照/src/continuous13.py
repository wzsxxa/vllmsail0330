"""Submit a mixed list once. Each free HTTP worker immediately fetches the next request."""
import random,sys,json
import concurrent.futures as cf
from pathlib import Path
import measure as m
from parallel13 import configs,batch
PROFILES=[(128,64,'report'),(640,96,'code'),(256,224,'math'),(128,32,'json'),
          (1536,64,'report'),(384,192,'code'),(1024,48,'math'),(512,128,'json')]
def plan(seed,rep,cap):
    rows=PROFILES*8
    random.Random(f'shift:{seed}:{rep}:{cap}').shuffle(rows)
    return rows
def cohorts(seed):
    cases=[]
    for rep in range(-1,3):
        caps=[8,16,32]
        order=(rep+seed)%3
        caps=caps[order:]+caps[:order]
        for cap in caps:cases.append((rep,cap))
    return cases
def run(tag,seed):
    hosts=configs([tag])
    assert '--data-parallel-size' not in hosts[0][1]['cmd']
    with (Path('raw',tag)/'rolling.jsonl').open('x',buffering=1)as f:
        for rep,cap in cohorts(seed):
            specs=plan(seed,rep,cap);jobs=[]
            for i,(s,n,kind) in enumerate(specs):
                key=('rolling',seed,rep,cap,i)
                jobs.append((i,0,m.prom(key,s,kind),n,m.sha(key)))
            with cf.ThreadPoolExecutor(cap)as pool:
                a=batch(pool,hosts,jobs,8192)
            a.update(rep=rep,cap=cap,seed=seed,tag=tag,kinds=[v[2] for v in specs])
            print(json.dumps(a,separators=(',',':')),file=f)
            print('rolling',tag,rep,cap,round(a['tps'],3),round(a['sec'],3),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
