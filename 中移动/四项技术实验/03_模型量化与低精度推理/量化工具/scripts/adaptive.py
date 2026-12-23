"""A calibration-driven W8A8 option. Per-module A16 bypass for sensitive paths."""
import os,json,itertools,torch,triton
import triton.language as tl
from pathlib import Path
import lowbit,intmm
from smooth import calibrate,scale

def policy():
    f=Path(__file__).resolve().parents[1]/'results/smooth.jsonl'
    rows=[json.loads(line) for line in f.read_text().splitlines()]
    selected={}
    for k,g in itertools.groupby(rows,lambda x:(x['i'],x['name'])):
        best=min(g,key=lambda x:x['fit8']+.25*x['fit16'])
        selected[k]=best['alpha'] if best['fit8']<=.035 else None
    assert len(selected)==256
    return selected

@triton.jit
def _prep(X,Inv,Q,A,K:tl.constexpr,BK:tl.constexpr):
    m=tl.program_id(0)
    k=tl.arange(0,BK)
    x=tl.load(X+m*K+k,k<K,0.).to(tl.float32)*tl.load(Inv+k,k<K,0.)
    s=tl.maximum(tl.max(tl.abs(x),0)/127.,1.e-12)
    q=(x/s+tl.where(x<0,-.5,.5)).to(tl.int32)
    tl.store(Q+m*K+k,q,k<K)
    tl.store(A+m,s)

@triton.jit
def _single(X,Z,S,Inv,Y,N:tl.constexpr,K:tl.constexpr,P:tl.constexpr):
    p=tl.program_id(0)
    n=p%P*(N//P)+p//P
    j=tl.arange(0,1024)
    a=tl.full((1024,),0.,tl.float32)
    for off in tl.static_range(0,K,1024):
        k=j+off
        x=tl.load(X+k).to(tl.float32)*tl.load(Inv+k)
        a+=x*tl.load(Z+n*K+k).to(tl.float32)
    tl.store(Y+n,tl.sum(a,0)*tl.load(S+n).to(tl.float32))

@triton.jit
def _once(X,Inv,Y,K:tl.constexpr):
    k=tl.program_id(0)*256+tl.arange(0,256)
    tl.store(Y+k,tl.load(X+k).to(tl.float32)*tl.load(Inv+k))

def run(x,z,s,inv):
    n,k=z.shape
    x=x.contiguous().view(-1,k);m=x.shape[0]
    y=x.new_empty((m,n))
    if m==0:return y
    if m==1:
        if os.getenv("WQ")=="adapt2":
            u=torch.empty_like(x)
            _once[(k//256,)](x,inv,u,k,num_warps=2)
            return lowbit.run(u,z,s)
        _single[(n,)](x,z,s,inv,y,n,k,{34816:32,16384:256}.get(n,128),num_warps=4)
        return y
    a=x.new_empty((m,),dtype=torch.float32)
    q=x.new_empty((m,k),dtype=torch.int8)
    _prep[(m,)](x,inv,q,a,k,triton.next_power_of_2(k),num_warps=16)
    if os.getenv('NATIVE_MM'):
        import vendor
        if vendor.eligible(m,n,k):
            return vendor.linear(q,z,a,s,y)
    if m<=16:
        bm,bn,bk,nw=16,64 if n in (34816,14336) else 32,256,4 if n==34816 else 2
    elif m>=1024 and os.getenv('LONGTILE'):
        bm,bn,bk,nw=(128,128,64,4) if n==34816 or k==17408 else (128,256,64,8)
    else:bm,bn,bk,nw=64,128,128,4
    intmm._imm[(n//bn,triton.cdiv(m,bm))](q,z,a,s,y,m,n,k,bm,bn,bk,num_warps=nw,num_stages=3)
    return y

def install():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    original=UnquantizedLinearMethod.apply
    @torch.library.custom_op('zq_lab::scaled_linear',mutates_args=())
    def project(x:torch.Tensor,z:torch.Tensor,s:torch.Tensor,inv:torch.Tensor)->torch.Tensor:
        return run(x,z,s,inv).view(*x.shape[:-1],s.shape[0])
    @project.register_fake
    def fake(x,z,s,inv):return x.new_empty((*x.shape[:-1],s.shape[0]))
    def apply(self,layer,x,bias=None):
        if hasattr(layer,'zq_inv'):
            assert bias is None and x.dtype==torch.bfloat16
            return project(x,layer.weight,layer.zq_scale,layer.zq_inv)
        return original(self,layer,x,bias)
    UnquantizedLinearMethod.apply=apply
