import sys,json
import measure as m
if __name__=='__main__':
    m.boot(sys.argv[1])
    with (m.dest/'slices.jsonl').open('x',buffering=1)as out:
        for i,kind in enumerate(['report']*4+['math','json','copy','code']*3,1):
            p=m.prom(('dispatch',i),512,kind);before=m.stats()
            a=m.req(p,192)
            v=dict(seq=i,kind=kind,diff=m.diff(before),**a)
            print(json.dumps(v,separators=(',',':')),file=out)
            print(i,kind,a['e2e'],flush=True)
