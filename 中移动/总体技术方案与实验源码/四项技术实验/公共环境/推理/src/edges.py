"""Paired service boundary. Fix each source at the same input, vary answer length independently.
Other indices are unseen during the operating point selection. Cache salts isolate every request.
"""
import measure as m,requests,sys,json,random
from buffer import buffered
def run():
    m.boot(sys.argv[1]);requests.Response.iter_lines=buffered
    shapes=[(2048,32),(2048,64),(2048,128),(4096,64),(4096,128),(7168,64)]
    with (m.dest/'edge.jsonl').open('x',buffering=1)as out:
        def submit(stage,rep,s,n):
            k=('rep_b',31,1,s,n,'report',rep,0)if stage=='recover'else('budget',2009,rep,s)
            p=m.prom(k,s)
            before=m.stats()
            salt=m.sha(('budget',stage,rep,s,n))
            z=m.now()
            r=m.req(p,n,True,cache_salt=salt)
            sec=m.now()-z
            dd=m.diff(before)
            assert dd.get('prefix_cache_hits_total',0)==0 and r['n']==len(r['ids'])==n
            dig={k:m.sha(r['ids'][:k])for k in [32,64,128]if k<=n}
            r.pop('ids');r.pop('t')
            record=dict(stage=stage,rep=rep,sec=sec,tps=n/sec,delta=dd,dig=dig,**r)
            print(json.dumps(record,separators=(',',':')),file=out)
            print(stage,rep,s,n,round(sec,4),round(record['tps'],3),flush=True)
        for s,n in shapes:submit('probe',-1,s,n)
        for rep in range(5):submit('recover',rep,2048,64)
        for rep in range(24):
            for s,n in shapes[rep%6:]+shapes[:rep%6]:submit('trial',rep,s,n)
if __name__=='__main__':run()
