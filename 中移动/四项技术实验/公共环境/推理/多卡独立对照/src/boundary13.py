"""Constant concurrency. Within repetition and input length, vary only the output budget."""
import concurrent.futures as cf, json, sys
from pathlib import Path
import measure as m
from parallel13 import batch,configs
from sweepplan import N,SCHEDULE,SIZES,SEED,salt,plan

def make_inputs(rep):
    # Use one sequence for all lengths, preserving its chat template suffix.
    start,tail=m.wrap()
    assert len(start)+len(tail)<min(SIZES) and tail
    texts=[m.prom(('sweep',SEED,rep,i),max(SIZES),'report')for i in range(N)]
    groups={s:[v[:s-len(tail)]+tail for v in texts]for s in SIZES}
    assert groups[max(SIZES)]==texts
    for s,rows in groups.items():
        assert all(len(v)==s and v[-len(tail):]==tail for v in rows)
        assert len({m.sha(v)for v in rows})==N
    return groups

def run(tags):
    root=Path('raw')
    record=json.loads((root/'sweep_plan.json').read_bytes())
    assert record['plan']==plan(Path('.'))and tuple(tags)in SCHEDULE
    hosts=configs(tags)
    already=set()
    prompts={r:make_inputs(r)for r in {z[2]for z in record['plan']['order']}}
    dest=root/tags[0]/'boundary.jsonl'
    with dest.open('x',buffering=1)as f,cf.ThreadPoolExecutor(N)as pool:
        for s,n,r in record['plan']['order']:
            jobs=[]
            for i,p in enumerate(prompts[r][s]):
                key=salt(r,i,s,n)
                assert key not in already
                already.add(key)
                jobs.append((i,(r+i)%len(tags),p,n,key))
            obs=batch(pool,hosts,jobs,8192)
            assert obs['tokens']==n*N and [z['q']for z in obs['rows']]==[m.sha(v)for v in prompts[r][s]]
            obs.update(rep=r,s=s,n=n,tags=tags,chunk=8192,seed=SEED,keys=m.sha([j[-1]for j in jobs]))
            print(json.dumps(obs,separators=(',',':')),file=f)
            print('sweep',tags[0],r,s,n,round(obs['tps'],2),flush=True)
if __name__=='__main__':run(sys.argv[1].split(','))
