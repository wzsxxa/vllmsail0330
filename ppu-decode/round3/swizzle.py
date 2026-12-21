"""Sweep transfer order, and paired gate/up epilogue. No weight reordering."""
from statistics import median
import json
import torch
import triton
import triton.language as tl
from memory import _mv, timing


@triton.jit
def _swiglu(X,W,Y,N:tl.constexpr,K:tl.constexpr,C:tl.constexpr,PERM:tl.constexpr):
    p = tl.program_id(0)
    if PERM:
        p = (p % PERM) * (N//PERM) + p//PERM
    c = tl.arange(0,C)
    a = tl.full((C,),0.,tl.float32)
    b = tl.full((C,),0.,tl.float32)
    for i in tl.static_range(0,K,C):
        x = tl.load(X+c+i).to(tl.float32)
        gate = tl.load(W+p*K+c+i).to(tl.float32)
        up = tl.load(W+(p+N)*K+c+i).to(tl.float32)
        a += x*gate
        b += x*up
    ga = tl.sum(a,axis=0).to(tl.bfloat16).to(tl.float32)
    gb = tl.sum(b,axis=0).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+p,ga*tl.sigmoid(ga)*gb)


def candidate(x,w,y,spec):
    n,k=w.shape
    mode,c,nw,perm=spec
    if mode=="mv":
        assert not perm or n%perm==0
        _mv[(n,)](x,w,y,n,k,1,c,False,perm,False,num_warps=nw)
    else:
        assert not perm or n%(2*perm)==0
        _swiglu[(n//2,)](x,w,y,n//2,k,c,perm,num_warps=nw)


def test(n,k):
    copies = 8 if n<100000 else 2
    x = torch.randn((1,k), device="cuda",dtype=torch.bfloat16)
    w = torch.randn((copies,n,k),device=x.device,dtype=x.dtype)
    out = torch.empty((1,n),device=x.device,dtype=x.dtype)
    y = out[:,:n//2]
    ref = torch.nn.functional.linear(x,w[-1])
    gate,up = ref.chunk(2,-1)
    act = (torch.nn.functional.silu(gate.float())*up.float()).bfloat16()
    def report(spec):
        def cycle():
            for a in w.unbind():
                if spec is None:
                    torch.mm(x,a.T,out=out)
                else:
                    candidate(x,a,out,spec)
        times = [t/copies for t in timing(cycle, repeats=5, loops=4)]
        observed, expected = (out,ref) if not spec or spec[0]=="mv" else (y,act)
        err = ((observed.float()-expected.float()).norm()/expected.float().norm()).item()
        assert err < .002
        print(json.dumps(dict(n=n,k=k,kind=spec[0] if spec else "mm",spec=spec or 0,
                              diff=(observed!=expected).sum().item(),rel_l2=err, us=median(times),
                              gb_s=n*k*.002/median(times),times=times)),flush=True)
    report(None)
    for nw in [4,8,16,32]:
        for p in [16,32,64,128,256,512,1024,2048]:
            if n%p==0 and (k==5120 or (p<=256 and nw<=16)):
                report(("mv",1024,nw,p))
    if n==34816:
        for nw in [2,4,8,16]:
            for p in [0,32,64,128,256,512,1024]:
                for c in (512,1024):
                    report(("swiglu",c,nw,p))
    report(None)


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(206)
    for shape in [(34816,5120),(5120,6144),(16480,5120),(14336,5120),(248320,5120),(5120,17408)]:
        test(*shape)
