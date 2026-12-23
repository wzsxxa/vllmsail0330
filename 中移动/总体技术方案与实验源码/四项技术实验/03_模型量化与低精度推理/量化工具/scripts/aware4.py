"""Input-aware 4-bit calibration on the physical (packed) projections."""
import json,os,torch,triton
import triton.language as tl
from pathlib import Path
from smooth import calibrate,parts,w
from lowbit import encode,decoded
@triton.jit
def _scale(X,A,Y,K:tl.constexpr):
    u=tl.program_id(0)*256+tl.arange(0,256)
    tl.store(Y+u,tl.load(X+u).to(tl.float32)*tl.load(A+u%K))
def evaluate(i,name,names,log):
    _,x=calibrate(i,name,True)
    wt=torch.cat([w(i,k)for k in names]).float()
    ref=x@wt.T
    for alpha in [0.,.25,.5,.75]:
        d=x[:128].abs().mean(0).clamp(min=1.e-4).pow(alpha)
        z=decoded(*encode(wt*d,4,64))
        y=(x*d.reciprocal()).bfloat16().float()@z.float().T
        u={'i':i,'name':name,'alpha':alpha}
        for key,iv in [('fit',slice(None,128)),('eval',slice(128,None))]:
            u[key]=float((y[iv]-ref[iv]).norm()/ref[iv].norm())
        print(json.dumps(u),file=log,flush=True)
def select():
    data={}
    for row in (Path(__file__).resolve().parents[1]/'results/aware.jsonl').read_text().splitlines():
        t=json.loads(row)
        k=t['i'],t['name']
        if k not in data or data[k]['fit']>t['fit']:data[k]=t
    assert len(data)==256
    return {k:r['alpha']for k,r in data.items()}
def apply(x,z,s,inv):
    import lowbit
    q=x.contiguous().view(-1,z.shape[1]);tmp=torch.empty_like(q)
    if q.numel():_scale[(q.numel()//256,)](q,inv,tmp,q.shape[1],num_warps=2)
    return lowbit.run(tmp,z,s,'sep' if len(tmp)>64 else 'auto')
def get_scale(i,name,a):
    p=Path(os.environ['Z'])/'raw'
    x=torch.cat([torch.load(p/f'{j}-{i}-{name}.cal',weights_only=True)['test'] for j in range(4)]).cuda().float()
    return x.abs().mean(0).clamp(min=1.e-4).pow(a)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    with open('results/aware.jsonl','x') as log:
        for i in range(64):
            for name,items in parts(i).items():evaluate(i,name,items,log)
            print(i,flush=True)
