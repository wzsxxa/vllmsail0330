"""Partial INT32 sums per activation group, scaled and accumulated without storing partial matrices."""
import os,json,statistics as st
from pathlib import Path
import torch,triton,lowbit
import triton.language as tl

@triton.jit
def _gprep(X,Inv,Q,A,K:tl.constexpr,G:tl.constexpr,BK:tl.constexpr):
    p=tl.program_id(0)
    u=tl.arange(0,BK);idx=p*G+u
    x=tl.load(X+idx,u<G,0.).to(tl.float32)*tl.load(Inv+(p*G)%K+u,u<G,0.)
    s=tl.maximum(tl.max(tl.abs(x),0)/127.,1.e-12)
    q=(x/s+tl.where(x<0,-.5,.5)).to(tl.int32)
    tl.store(Q+idx,q,u<G)
    tl.store(A+p,s)

@triton.jit
def _gmm(X,Z,A,S,Y,M,N:tl.constexpr,K:tl.constexpr,G:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    m=tl.program_id(1)*BM+tl.arange(0,BM)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    value=tl.full((BM,BN),0.,tl.float32)
    for group in range(0,K//G):
        acc=tl.full((BM,BN),0,tl.int32)
        for off in range(0,G,BK):
            k=group*G+off+tl.arange(0,BK)
            x=tl.load(X+m[:,None]*K+k[None,:],m[:,None]<M,0)
            w=tl.load(Z+n[:,None]*K+k[None,:])
            acc=tl.dot(x,tl.trans(w),acc,out_dtype=tl.int32)
        a=tl.load(A+m*(K//G)+group,m<M,0.)
        value+=acc.to(tl.float32)*a[:,None]
    scale=tl.load(S+n).to(tl.float32)
    tl.store(Y+m[:,None]*N+n[None,:],value*scale[None,:],m[:,None]<M)

def multiply(x,z,s,inv,ng,params):
    bm,bn,bk,nw,stages=params;m,k=x.shape;n=z.shape[0];g=k//ng
    assert n%bn==g%bk==k%ng==0
    y=x.new_empty((m,n))
    q=torch.empty_like(x,dtype=torch.int8)
    a=x.new_empty((m,ng),dtype=torch.float32)
    _gprep[(m*ng,)](x,inv,q,a,k,g,triton.next_power_of_2(g),num_warps=8 if g>=2048 else 4)
    _gmm[(n//bn,triton.cdiv(m,bm))](q,z,a,s,y,m,n,k,g,bm,bn,bk,num_warps=nw,num_stages=stages)
    return y
def check(q,z,s,inv,ng):
    m,k=q.shape;n=z.shape[0]
    x=(q.float()*inv).view(m,ng,k//ng)
    a=x.abs().amax(-1,keepdim=True).div(127.).clamp(min=1e-12)
    u=torch.trunc(x/a+.5*x.sign()).float()
    v=torch.zeros(m,n,device='cuda')
    for j in range(ng):
        v.addcmul_(u[:,j]@z.float().view(n,ng,k//ng)[:,j].T,a[:,j])
    return (v*s.T.float()).bfloat16()
tunes=[(128,128,64,4,3),(128,128,64,8,3),(128,256,64,8,3),(64,128,128,4,3),(128,128,128,8,2),(64,128,64,4,3),(64,256,64,4,3),(128,64,64,4,3),(64,64,128,4,3)]
def trial(n,k,m,f):
    w=torch.randn((n,k),device='cuda',dtype=torch.bfloat16)*.015625
    z,s=lowbit.encode(w,8,k)
    x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16);inv=torch.rand(k,device='cuda')+.5
    def emit(t,ng):
        if t=='w8':fn=lambda:lowbit.run(x,z,s,'sep')
        elif t=='bf':fn=lambda:torch.nn.functional.linear(x,w)
        else:fn=lambda:multiply(x,z,s,inv,ng,t)
        rel=None
        if ng:
            result=fn()[:45].float()
            rel=float((result-ref).norm()/ref.norm())
            if not rel<0.0005:raise ValueError((t,ng,n,k,m,rel))
        ts=lowbit.timing(fn,loops=2,repeats=5)
        print(json.dumps(dict(n=n,k=k,m=m,ng=ng,p=t,us=st.median(ts),times=ts,rel=rel)),file=f,flush=True)
        print(n,k,m,ng,t,round(st.median(ts)),flush=True)
    for t in ('bf','w8'):emit(t,0)
    for ng in (2,4,8,16):
        ref=check(x[:45],z,s,inv,ng).float()
        for params in tunes:
            if k//ng%params[2]:continue
            try:emit(params,ng)
            except triton.runtime.errors.OutOfResources:continue
if __name__=='__main__':
    torch.cuda.set_stream(torch.cuda.Stream());torch.manual_seed(7429)
    torch.backends.cuda.matmul.allow_tf32=False
    with open('results/groupmm.jsonl','x')as f:
        for n,k in [(5120,17408),(5120,6144)]:
            for m in (4608,2048):trial(n,k,m,f)

def policy():
    import collections
    files=Path(__file__).resolve().parents[1]/'results'
    sets=collections.defaultdict(list)
    for line in (files/'groupfit.jsonl').read_text().splitlines():
        r=json.loads(line)
        sets[r['i'],r['name'],r['ng']].append(r)
    out={}
    for ng in [2,4,8]:
        for (i,name,n),batch in sets.items():
            if n!=ng or (i,name)in out:continue
            best=min(batch,key=lambda x:x['fit8']+.25*x['fit16'])
            if best['fit8']<=.035:out[i,name]=(best['alpha'],n)
    return out
def dispatch(x,z,s,inv,ng):
    import aware4
    k=z.shape[1]
    t=x.contiguous().view(-1,k);m=t.shape[0]
    if m<1024:return aware4.apply(t,z,s,inv)
    tile=(128,128,64,4,3)if ng==2 and k==17408 and m>=4096 else(64,128,128,4,3)
    return multiply(t,z,s,inv,ng,tile)
def install():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    original=UnquantizedLinearMethod.apply
    @torch.library.custom_op('zq_lab::grouped_linear',mutates_args=())
    def project(x:torch.Tensor,z:torch.Tensor,s:torch.Tensor,inv:torch.Tensor,ng:int)->torch.Tensor:
        return dispatch(x,z,s,inv,ng).view(*x.shape[:-1],s.shape[0])
    @project.register_fake
    def fake(x,z,s,inv,ng):return x.new_empty((*x.shape[:-1],s.shape[0]))
    def apply(self,layer,x,bias=None):
        if hasattr(layer,'zq_ng'):
            assert bias is None and x.dtype==torch.bfloat16
            return project(x,layer.weight,layer.zq_scale,layer.zq_inv,layer.zq_ng)
        return original(self,layer,x,bias)
    UnquantizedLinearMethod.apply=apply
