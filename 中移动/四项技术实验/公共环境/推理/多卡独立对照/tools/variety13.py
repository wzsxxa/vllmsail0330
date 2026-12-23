"""Compare matched changes and within-configuration reruns on the same test items."""
from paired13 import *
def rows_for(ds):
    tags=['ms8a','ms8k','ms8b','ms8kb']
    for t in tags:
        u=server(t);assert u['tp']==8 and u['cards']==list(range(4,12))
    for a,b in (('ms8a','ms8b'),('ms8k','ms8kb')):
        x,y=(j(D/k/'runner.json') for k in (a,b))
        assert x['cmd']==y['cmd'] and x['checkpoint']==y['checkpoint'] and x['env']==y['env']
        assert x['end_ts']<y['ts']
        simple_score(a,b,ds)
    records=[]
    for row in zip(*(sorted(read(t,ds),key=lambda v:v['i'])for t in tags),strict=True):
        assert len({(v['q'],v['i'],v['gold'])for v in row})==1
        a,b,c,d=[v['hit']for v in row]
        records.append((row,dict(same_base=a!=c,same_opt=b!=d,first=a!=b,second=c!=d,
               lost=a and not b and c and not d,fixed=not a and b and not c and d)))
    return records
def stability():
    result={}
    for ds in ('ceval','gsm'):
        data=rows_for(ds)
        total={k:sum(v[k]for r,v in data)for k in data[0][1]}
        total.update(n=len(data),consistently_lost=[r[0]['i']for r,v in data if v['lost']],consistently_fixed=[r[0]['i']for r,v in data if v['fixed']])
        result[ds]=total
    return result
if __name__=='__main__':print(stability())
