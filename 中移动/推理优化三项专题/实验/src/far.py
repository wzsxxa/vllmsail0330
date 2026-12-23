"""Long-range retrieval including version replacement and rollback tests."""
import json,sys
import measure as m
from sessions import bill,ask
m.boot(sys.argv[1])
seed=998
with (m.dest/'far.jsonl').open('x',buffering=1)as f:
    for n in [2600,3650,5400,7300]:
        for sid in range(3):
            hist=[]
            for kind,turn,pos,p,gold in bill(0,n,sid,seed):
                l=max((next((k for k,(a,b)in enumerate(zip(p,q))if a!=b),min(len(p),len(q))) for q in hist),default=0)
                assert len(p)<131060
                r=ask(p);r.update(kind=kind,turn=turn,lines=n,session=sid,seed=seed,pos=pos,gold=gold,hit=gold==r['answer'],shared=l)
                print(json.dumps(r,separators=(',',':')),file=f)
                print(n,sid,turn,r['s'],r['hit'],int(r['delta'].get('prefix_cache_hits_total',0)),round(r['elapsed'],3),flush=True)
                hist.append(p)
