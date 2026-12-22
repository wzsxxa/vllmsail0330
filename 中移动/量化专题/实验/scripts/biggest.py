"""Direct 32768-token projection trials. Compare fused and materialized int32 output."""
import torch,triton,json,statistics as st
import triton.language as tl
import large,lowbit,intmm,adaptive
from micro import SHAPES
@triton.jit
def _finish(I,A,B,Y,N:tl.constexpr):
    k=tl.program_id(0)*1024+tl.arange(0,1024)
    x=tl.load(I+k).to(tl.float32)
    s=tl.load(A+k//N)*tl.load(B+k%N).to(tl.float32)
    tl.store(Y+k,x*s)
def separate(x,z,s,inv):
    m,k=x.shape;n=z.shape[0]
    q=torch.empty_like(x,dtype=torch.int8)
    a=x.new_empty((m,),dtype=torch.float32)
    adaptive._prep[(m,)](x,inv,q,a,k,triton.next_power_of_2(k),num_warps=16)
    y=x.new_empty((m,n))
    result=torch._int_mm(q,z.T)
    _finish[(m*n//1024,)](result,a,s,y,n)
    return y
def trial(n,k,f):
    m=32768
    w=torch.randn((n,k),device='cuda',dtype=torch.bfloat16)*.012
    z,s=lowbit.encode(w,8,k)
    x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)
    inv=torch.rand(k,device='cuda')+.5
    selected=(128,128,64,4,3)if n==34816 or k==17408 else(128,256,64,8,3)
    ref=large.mm(x,z,s,inv,selected)
    for config in [selected,'half','dequant','intmm']+[p for p in large.params if p!=selected]:
        try:
            def fn():
                if config=='half':return torch.nn.functional.linear(x,w)
                if config=='dequant':return lowbit.run(x,z,s,'sep')
                if config=='intmm':return separate(x,z,s,inv)
                return large.mm(x,z,s,inv,config)
            y=fn();torch.cuda.synchronize()
            eq=None;err=None
            if config not in ('half','dequant'):
                eq=torch.equal(ref,y)
                err=float((ref[::67].float()-y[::67].float()).norm()/ref[::67].float().norm())
                assert err<.001
            times=lowbit.timing(fn,loops=1,repeats=5)
            d=dict(m=m,n=n,k=k,params=config,main=selected==config,us=st.median(times),times=times,same=eq,error=err)
            print(n,k,config,round(d['us']),eq,flush=True)
        except (RuntimeError,NotImplementedError,triton.runtime.errors.OutOfResources)as e:
            print(n,k,config,str(e)[:120],flush=True)
            d=dict(m=m,n=n,k=k,params=config,failed=type(e).__name__)
        print(json.dumps(d),file=f,flush=True)
if __name__=='__main__':
    with open('results/biggest.jsonl','x')as f:
        for n,k in SHAPES:trial(n,k,f)
