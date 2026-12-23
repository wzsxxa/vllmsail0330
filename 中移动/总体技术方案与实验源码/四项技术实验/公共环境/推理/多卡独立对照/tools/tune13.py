"""Choose a fixed cutoff and block size using only collective microbenchmarks.
Per-deployment tuning reads no service rates, answers or task scores.
"""
from paired13 import *
SHAPES=(1,2,4,8,12,16,24,32)
def tune(n):
    u=micro('out'+str(n));candidates=[]
    for width in [128,256,512,1024]:
        v=micro(('stage' if width==128 else f'tile{width}_')+str(n))
        for cut in [0,1,2,4,8]:
            used=[];saving=[]
            for q in SHAPES:
                spec=u[q] if q<=cut else v[q]
                if spec['direct']>spec['base']*.95:break
                used.append(q);saving.append(spec['base']-spec['direct'])
            if not used or used[-1]<=cut:continue
            candidates.append(dict(algorithm='staged' if width==128 else f'stage{width}',width=width,
                 cut=cut,rows=used[-1],score=sum(saving),saving=saving))
    choice=max(candidates,key=lambda z:z['score'])
    return dict(world=n,**choice,candidates=candidates)
if __name__=='__main__':
    n=int(sys.argv[1]);x=tune(n)
    if '--write'in sys.argv:
        with (D/f'tuned{n}.json').open('x')as f:print(json.dumps(x,indent=1),file=f)
    print(x['algorithm'],x['cut'],x['rows'],x['score'])
