"""Controlled document branches. Charge the extra prefix invocation, include no-work and wrong-boundary controls. 
No hidden engine state is copied or manufactured; only the public inference endpoint is used.
"""
import requests,sys,json,collections
import measure as m
from buffer import buffered
def run():
    m.boot(sys.argv[1])
    requests.Response.iter_lines=buffered
    lengths=[4096,8192];modes=['direct','left','late']
    with (m.dest/'branch.jsonl').open('x',buffering=1)as out:
        for n in lengths:
            for rep in range(-1,5):
                p=m.prom(('review',n,rep),n,'report')
                edits=[p[:],p[:],p[:]]
                for j in [1,2]:
                    q=edits[j];q[n//2]=50000+j
                    assert q[n//2]!=p[n//2]
                for mode in modes[rep%3:]+modes[:rep%3]:
                    salt=m.sha(('review',m.tag0,n,rep,mode))
                    rows=[]
                    work=([(p[:(n//2 if mode=='left'else n*7//8)],1)]if mode!='direct'else[]) + [(a,32)for a in edits]
                    for a,k in work:
                        before=m.stats()
                        start=m.now()
                        x=m.req(a,k,False,cache_salt=salt)
                        sec=m.now()-start
                        rows.append(dict(x,sec=sec,delta=m.diff(before)))
                    print(json.dumps(dict(rep=rep,n=n,mode=mode,rows=rows),separators=(',',':')),file=out)
                    print(n,rep,mode,[int(q['delta'].get('prefix_cache_hits_total',0))for q in rows],round(sum(v['sec']for v in rows),2),flush=True)
if __name__=='__main__':run()
