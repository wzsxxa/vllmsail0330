"""Weighted scale updates within each 32-column group; no codebook layout change."""
from aware4 import *
import lowbit
@triton.jit
def _update(X,H,S,K:tl.constexpr):
    p=tl.program_id(0)
    u=tl.arange(0,256)
    x=tl.reshape(tl.load(X+p*256+u),(8,32))
    h=tl.reshape(tl.load(H+(p*256+u)%K),(8,32))
    s=tl.maximum(tl.max(tl.abs(x),axis=1)/7.,1.e-7)
    for it in tl.static_range(0,3):
        z=tl.minimum(7.,(tl.abs(x)/s[:,None]+0.5).to(tl.int32).to(tl.float32))
        f=tl.sum(tl.abs(x)*z*h,axis=1)
        e=tl.sum(z*z*h,axis=1)
        s=tl.where(e>0,tl.maximum(f/tl.maximum(e,1.e-30),1.e-7),s)
    tl.store(S+p*8+tl.arange(0,8),s)
def calibrated(i,name,w,alpha):
    if os.getenv('CAL_TABLE')=='1':
        from cal_table import lookup
        d=lookup(i,name,'scale')
        h=lookup(i,name,'weight')
    else:
        p=Path(os.environ['Z'])/'raw'
        samples=torch.cat([torch.load(p/f'{j}-{i}-{name}.cal',weights_only=True)['test'] for j in range(4)]).cuda().float()
        d=samples.abs().mean(0).clamp(min=1.e-4).pow(alpha)
        h=(samples/d).square().mean(0).clamp(min=1.e-10).contiguous()
    x=(w.float()*d).contiguous()
    n,k=x.shape
    s=x.new_empty((n,k//32),dtype=torch.float16)
    _update[(n*k//256,)](x,h,s,k,num_warps=4)
    z=(x.view(n,-1,32)/s.float()[:,:,None]).round().clamp(-7,7).to(torch.int8).view(n,k)
    packed=(z[:n//2]+8).to(torch.uint8) | ((z[n//2:]+8).to(torch.uint8)<<4)
    return packed,s,d
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    selected=select()
    with open('results/refit4.jsonl','x') as f:
        for i in range(64):
            for name,names in parts(i).items():
                a=selected[i,name]
                wt=torch.cat([w(i,n) for n in names])
                z,s,d=calibrated(i,name,wt,a)
                _,x=calibrate(i,name,True)
                yh=x[128:]@wt.float().T
                inp=(x[128:]*d.reciprocal()).bfloat16().float()
                raw=lowbit.decoded(*lowbit.encode(wt,4,32))
                orig=lowbit.decoded(*lowbit.encode(wt.float()*d,4,32))
                def rel(y):return float((y-yh).norm()/yh.norm())
                out=lowbit.decoded(z,s)
                loss=dict(raw=rel(x[128:]@raw.float().T),before=rel(inp@orig.float().T),after=rel(inp@out.float().T))
                assert torch.isfinite(s).all()
                print(json.dumps(dict(i=i,name=name,alpha=a,**loss)),file=f,flush=True)
            print(i,flush=True)
