"""One kernel performs row normalization, signed FWHT, K/V quantization and scatter.
Only for the d256,4-head AoS layout. Caller supplies valid unique slots or -1.
"""
import torch,triton
import triton.language as tl
@triton.jit
def _write(K,V,J,Sign,Threshold,Cache,Meta,SK,SV,SP,Page:tl.constexpr):
    it=tl.program_id(0)
    t=it//4
    head=it%4
    pos=tl.load(J+t).to(tl.int64)
    if pos < 0:
        return
    base=(pos//Page)*SP+(pos%Page)*1048+head*262
    d=tl.arange(0,256)
    x=tl.load(K+t*SK+head*256+d).to(tl.float32)
    y=tl.load(V+t*SV+head*256+d).to(tl.float32)
    length=tl.sqrt(tl.sum(x*x,0))
    r=x*tl.load(Sign+d)/(length+1.e-8)
    for j in tl.static_range(0,8):
        p=1<<j
        r=tl.gather(r,d^p,axis=0)+tl.where((d&p)==0,r,-r)
    r*=0.0625
    # Compare to the median, then three nested subintervals.
    loc=tl.zeros((256,),tl.int32)
    for i in tl.static_range(0,4):
        step=8>>i
        loc+=tl.where(r>=tl.load(Threshold+loc+step-1),step,0)
    lo=tl.min(y,0)
    scale=tl.maximum((tl.max(y,0)-lo)/15.,1.e-8)
    index=tl.minimum(15,tl.maximum(0,((y-lo)/scale+0.5).to(tl.int32)))
    sh=4*tl.arange(0,2)
    u=tl.arange(0,128)
    a=tl.sum(tl.reshape(loc,(128,2))<<sh[None,:],1)
    b=tl.sum(tl.reshape(index,(128,2))<<sh[None,:],1)
    tl.store(Cache+base+u,a)
    tl.store(Cache+base+130+u,b)
    tl.store(Meta+base//2+64,length)
    tl.store(Meta+base//2+129,scale)
    tl.store(Meta+base//2+130,lo)
def write(k,v,cache,slots,sign,cut):
    assert k.shape[1:]==v.shape[1:]==(4,256) and k.stride()[1:]==v.stride()[1:]==(256,1)
    assert cache.stride()[1:]==(1048,262,1) and cache.shape[2:]==(4,262)
    assert cache.dtype==torch.uint8 and slots.ndim==1 and slots.is_contiguous()
    assert len(k)>=len(slots) and len(v)>=len(slots)
    if len(slots):
        _write[(len(slots)*4,)](k,v,slots,sign,cut,cache,cache.view(torch.float16),k.stride(0),v.stride(0),cache.stride(0),cache.shape[1],num_warps=1,num_stages=1)
