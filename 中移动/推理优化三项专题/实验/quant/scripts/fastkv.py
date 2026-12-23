"""Paired-nibble AoS attention for 4+4, d=256, RHT with norm correction.
Decodes directly from a possibly padded page. The state is [weighted sums, max, mass].
"""
import torch,triton
import triton.language as tl
from rotate import _one
@triton.jit
def _att(Q,C,H,Tab,L,Book,Z,ST,SP,Heads:tl.constexpr,Group:tl.constexpr,
         Page:tl.constexpr,S:tl.constexpr,B:tl.constexpr):
    h=tl.program_id(0)
    s=tl.program_id(1)
    b=tl.program_id(2)
    r=b*Heads+h
    d=tl.arange(0,128)
    even=tl.load(Q+r*256+2*d)
    odd=tl.load(Q+r*256+2*d+1)
    n=tl.load(L+b)
    span=tl.cdiv(n,S)
    start=span*s
    stop=tl.minimum(start+span,n)
    # Finite sentinel also covers graph-padding rows.
    peak=-1.e30
    mass=0.
    a=tl.zeros((128,),tl.float32)
    v=tl.zeros((128,),tl.float32)
    g=0.
    for j in range(start,stop,B):
        i=j+tl.arange(0,B)
        ok=i<stop
        page=tl.load(Tab+b*ST+i//Page,ok,0).to(tl.int64)
        base=page*SP+(i%Page)*1048+(h//Group)*262
        k=tl.load(C+base[:,None]+d[None,:],ok[:,None],0).to(tl.int32)
        u=tl.load(C+base[:,None]+130+d[None,:],ok[:,None],0).to(tl.int32)
        length=tl.load(H+base//2+64,ok,0.).to(tl.float32)
        step=tl.load(H+base//2+129,ok,0.).to(tl.float32)
        zero=tl.load(H+base//2+130,ok,0.).to(tl.float32)
        lo=tl.load(Book+(k&15))
        hi=tl.load(Book+(k>>4))
        dot=tl.sum(lo*even[None,:]+hi*odd[None,:],axis=1)
        norm=tl.sum(lo*lo+hi*hi,axis=1)
        score=tl.where(ok,dot*length*(0.0625/tl.sqrt(norm+1.e-16)),-1.e30)
        nxt=tl.maximum(peak,tl.max(score,0))
        shrink=tl.exp(peak-nxt)
        w=tl.exp(score-nxt)
        mass=mass*shrink+tl.sum(w,0)
        coeff=w*step
        # A shared per-row offset applies to every component of the V vector.
        g=g*shrink+tl.sum(w*zero,0)
        a=a*shrink+tl.sum((u&15).to(tl.float32)*coeff[:,None],0)
        v=v*shrink+tl.sum((u>>4).to(tl.float32)*coeff[:,None],0)
        peak=nxt
    ptr=Z+(r*S+s)*258
    tl.store(ptr+d,a+g)
    tl.store(ptr+128+d,v+g)
    tl.store(ptr+256,peak)
    tl.store(ptr+257,mass)
@triton.jit
def _merge(Z,Y,S:tl.constexpr,D:tl.constexpr):
    r=tl.program_id(0)
    d=tl.program_id(1)*D+tl.arange(0,D)
    s=tl.arange(0,S)
    z=Z+(r*S+s)*258
    m=tl.load(z+256)
    l=tl.load(z+257)
    t=tl.exp(m-tl.max(m,0))
    denom=tl.maximum(tl.sum(l*t,0),1.e-12)
    a=tl.sum(tl.load(z[:,None]+d[None,:])*t[:,None],0)
    tl.store(Y+r*256+2*(d%128)+d//128,a/denom)
def fast(q,cache,table,lens,sign,book,splits=32,tile=8,warps=1,width=32):
    b,h,d=q.shape
    assert (d,cache.shape[-2],cache.shape[-1])==(256,4,262) and h%4==0
    assert cache.stride()[1:]==(1048,262,1) and cache.stride(0)%2==0 and cache.dtype==torch.uint8
    assert table.stride(-1)==1 and lens.stride(-1)==1 and splits&(splits-1)==0
    assert sign.dtype==book.dtype==torch.float32 and sign.is_contiguous() and book.is_contiguous()
    v=torch.empty(q.shape,device=q.device,dtype=torch.float32)
    z=torch.empty((b,h,splits,258),device=q.device,dtype=torch.float32)
    y=torch.empty(q.shape,dtype=q.dtype,device=q.device)
    _one[(b*h,)](q.contiguous(),sign,v,num_warps=1)
    _att[(h,splits,b)](v,cache,cache.view(torch.float16),table,lens,book,z,
        table.stride(0),cache.stride(0),h,h//4,cache.shape[1],splits,tile,num_warps=warps,num_stages=1)
    _merge[(b*h,256//width)](z,y,splits,width,num_warps=2,num_stages=1)
    return y
