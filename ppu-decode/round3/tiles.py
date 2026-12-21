"""Larger vector tiles with masked tails. Only measure after correctness checks."""
import json
from statistics import median

import torch
import triton
import triton.language as tl

from memory import timing
from swizzle import candidate


@triton.jit
def _tile_mv(X, W, Out, N:tl.constexpr, K:tl.constexpr, WIDTH:tl.constexpr,
             PERM:tl.constexpr, GLU:tl.constexpr, R:tl.constexpr):
    p = tl.program_id(0)
    if PERM:
        p = (p % PERM) * ((N//R)//PERM) + p//PERM
    r = p * R + tl.arange(0,R)
    c = tl.arange(0,WIDTH)
    a = tl.full((R,WIDTH), 0., tl.float32)
    if GLU:
        b = tl.full((R,WIDTH), 0., tl.float32)
    for i in tl.static_range(0,K,WIDTH):
        col = c + i
        x = tl.load(X+col, col<K, 0.).to(tl.float32)
        w = tl.load(W + r[:,None]*K + col[None,:], col[None,:]<K, 0.).to(tl.float32)
        a += w * x[None,:]
        if GLU:
            up = tl.load(W + (r[:,None]+N)*K + col[None,:], col[None,:]<K, 0.).to(tl.float32)
            b += up * x[None,:]
    y = tl.sum(a,axis=1)
    if GLU:
        gate = y.to(tl.bfloat16).to(tl.float32)
        other = tl.sum(b,axis=1).to(tl.bfloat16).to(tl.float32)
        y = gate*tl.sigmoid(gate)*other
    tl.store(Out+r,y)


def launch(x,w,y,spec):
    kind,width,warps,perm,r = spec
    n,k = w.shape
    if kind == "swiglu":
        n //= 2
    assert not perm or n % (r*perm) == 0
    assert n % r == 0 and x.shape == (1,k) and y.shape == (1,n)
    assert x.is_contiguous() and y.is_contiguous() and w.is_contiguous()
    _tile_mv[(n//r,)](x,w,y,n,k,width,perm,kind=="swiglu",r,num_warps=warps)


def sweep(n,k,perm,glu=False):
    copies = 8
    x = torch.randn((1,k),device="cuda",dtype=torch.bfloat16)
    weights = torch.randn((copies,n,k),device=x.device,dtype=x.dtype)
    w = weights.unbind()
    y = torch.nn.functional.linear(x,w[-1])
    if glu:
        gate,up = y.float().chunk(2,dim=-1)
        y = (torch.nn.functional.silu(gate)*up).bfloat16()
    ref = y.clone()
    kind = "swiglu" if glu else "mv"
    baseline = (kind,1024,8,perm)
    def check(spec):
        op = candidate if len(spec)==4 else launch
        def cycle():
            for matrix in w:
                op(x,matrix,y,spec)
        cycle()
        err = ((y.float()-ref).norm()/ref.float().norm()).item()
        assert err < .002
        times = [t/copies for t in timing(cycle,5,4)]
        print(json.dumps(dict(n=n,k=k,spec=spec,rel_l2=err,diff=(ref!=y).sum().item(),
                              us=median(times),gb_s=n*k*.002/median(times),times=times)),flush=True)
    check(baseline)
    for r in (1,2):
        for width in (1024,2048,4096,8192):
            for warps in (4,8,16,32):
                if width*r*(1+int(glu)) > warps*768 or width*r < warps*64:
                    continue
                for p in (perm,0,perm//2):
                    if (n//(1+int(glu)))%(r*max(1,p))==0:
                        check((kind,width,warps,p,r))
    check(baseline)


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(317)
    for shape in [(34816,5120,64,True),(5120,17408,256),(5120,6144,128),
                  (16480,5120,32),(34816,5120,64)]:
        sweep(*shape)
