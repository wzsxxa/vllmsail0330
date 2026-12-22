"""G32 four-bit tiles, loaded at a multiple of the scale group, on the TP1 shapes."""
import os,statistics as st,sys,json
import torch,triton
import triton.language as tl
import lowbit
@triton.jit
def _group(Z,S,n,j,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,FAST:tl.constexpr):
    k=j+tl.arange(0,BK)
    w=tl.load(Z+n[:,None]*K+k[None,:])
    a=j//32+tl.arange(0,BK//32)
    s0=tl.load(S+n[:,None]*(K//32)+a[None,:])
    s1=tl.load(S+(n[:,None]+N//2)*(K//32)+a[None,:])
    w0=w&15
    w1=w>>4
    if FAST==1:
        d0=((w0.to(tl.uint16)|0x6400).to(tl.uint16).to(tl.float16,bitcast=True)-tl.full((),1032.,tl.float16))
        d1=((w1.to(tl.uint16)|0x6400).to(tl.uint16).to(tl.float16,bitcast=True)-tl.full((),1032.,tl.float16))
    elif FAST==2:
        d0=(w0.to(tl.int8)-8).to(tl.float16)
        d1=(w1.to(tl.int8)-8).to(tl.float16)
    else:
        d0=w0.to(tl.float32)-8.
        d1=w1.to(tl.float32)-8.
    y0=tl.reshape(tl.reshape(d0,(BN,BK//32,32))*s0[:,:,None],(BN,BK))
    y1=tl.reshape(tl.reshape(d1,(BN,BK//32,32))*s1[:,:,None],(BN,BK))
    return y0.to(tl.bfloat16),y1.to(tl.bfloat16)
@triton.jit
def _core(X,Z,S,Y,M,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,FAST:tl.constexpr):
    m=tl.program_id(1)*16+tl.arange(0,16)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    a=tl.full((16,BN),0.,tl.float32)
    d=tl.full((16,BN),0.,tl.float32)
    for j in range(0,K,BK):
        k=j+tl.arange(0,BK)
        x=tl.load(X+m[:,None]*K+k[None,:],m[:,None]<M,0.)
        u,v=_group(Z,S,n,j,N,K,BN,BK,FAST)
        a=tl.dot(x,tl.trans(u),a)
        d=tl.dot(x,tl.trans(v),d)
    tl.store(Y+m[:,None]*N+n[None,:],a,m[:,None]<M)
    tl.store(Y+m[:,None]*N+n[None,:]+N//2,d,m[:,None]<M)
def run(x,z,s,params):
    bn,bk,w,sts,fast=params
    m=x.shape[0];n=s.shape[0];k=z.shape[1]
    assert (n//2)%bn==k%bk==0 and s.shape[1]==k//32
    y=x.new_empty((m,n))
    _core[(n//(bn*2),triton.cdiv(m,16))](x,z,s,y,m,n,k,bn,bk,fast,num_warps=w,num_stages=sts)
    return y
def trial(fn,n,k,m,mode='sweep'):
    weights=[torch.randn((n,k),device='cuda',dtype=torch.bfloat16)*.015625 for i in range(6)]
    z=[lowbit.encode(w,4,32) for w in weights]
    x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)
    ref=(x.float()@lowbit.decoded(*z[-1]).float().T)
    def test(a):
        def call(i):
            if a=='bf':return torch.nn.functional.linear(x,weights[i])
            if a=='single':return lowbit.run(x,*z[i])
            return run(x,*z[i],a)
        def cycle():
            for i in range(len(z)):call(i)
        val=call(-1).float()
        err=float((val-ref).norm()/ref.norm())
        if a!='bf':assert err<.012,(a,err)
        ts=[num/len(z) for num in lowbit.timing(cycle,loops=2,repeats=5)]
        out=dict(n=n,k=k,m=m,a=a,us=st.median(ts),rel=err,samples=ts)
        print(json.dumps(out),file=fn,flush=True)
        print(n,k,m,a,round(out['us'],2),flush=True)
    test('bf');test('single')
    for typ in [0,1,2]:
        for bn,bk,w,stage in [(16,128,2,3),(16,256,2,3),(16,256,4,3),(16,512,4,2),(32,128,2,3),(32,128,4,3),(32,256,4,3),(32,256,8,3),(32,512,8,2),(64,128,4,3),(64,256,8,3)]:
            try:test([bn,bk,w,stage,typ])
            except triton.runtime.errors.OutOfResources:continue
if __name__=='__main__':
    from micro import SHAPES
    torch.cuda.set_stream(torch.cuda.Stream());torch.manual_seed(12223)
    with open('results/nibble.jsonl','x')as f:
        for n,k in SHAPES:trial(f,n,k,8)
