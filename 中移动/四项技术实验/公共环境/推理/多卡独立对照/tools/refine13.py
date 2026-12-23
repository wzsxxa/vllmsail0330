"""One common reference vector per topology. Use no HTTP results for this selection."""
from paired13 import *
SHAPES=(1,2,4,8,16,24,32)
@lru_cache(None)
def refine(n):
    target={f'{kind}{width}':micro(f'{label}{width}_{n}')for kind,label in [('stage','tile'),('more','more')]for width in (256,512,1024)}
    target['staged']=micro('stage'+str(n))
    straight=micro('out'+str(n))
    ref={q:st.median(m[q]['base']for m in [straight,*target.values()])for q in straight}
    options=[]
    for name,v in target.items():
        for cut in (0,1,2,4,8):
            cost={q:(straight[q]if q<=cut else v[q])['direct'] for q in ref}
            stop=0
            for q in sorted(ref):
                if cost[q]>.95*ref[q]:break
                stop=q
            if stop<32:continue
            saving=[ref[q]-cost[q]for q in SHAPES]
            options.append(dict(algorithm=name,rows=stop,cut=cut,score=sum(saving),saving=saving,
               threads=int(name[-4:]) if name.endswith('1024')else 128 if name=='staged'else int(name[-3:]),
               blocks=64 if name.startswith('more')else 32))
    choice=max(options,key=lambda z:z['score'])
    return dict(world=n,**choice,reference={str(q):v for q,v in ref.items()},candidates=options)
if __name__=='__main__':
    n=int(sys.argv[1]);x=refine(n)
    if '--write'in sys.argv:
        with (D/f'final{n}.json').open('x')as f:print(json.dumps(x,indent=1),file=f)
    print(x['algorithm'],x['cut'],x['rows'],x['score'])
