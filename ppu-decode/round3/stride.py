"""Compare co-prime strides and rectangular row orders on checkpoint weights."""
from math import gcd
import json
import os
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from memory import timing
from retest_tiles import matrices
from swizzle import candidate
from tiles import launch


@triton.jit
def _stride(X,W,O,N:tl.constexpr,K:tl.constexpr,C:tl.constexpr,GLU:tl.constexpr,
            ORDER:tl.constexpr):
    p = tl.program_id(0)
    if ORDER > 0:
        p = (p * ORDER) % N
    elif ORDER < 0:
        p = (p % (-ORDER)) * (N//(-ORDER)) + p//(-ORDER)
    c = tl.arange(0,C)
    a = tl.full((C,),0.,tl.float32)
    if GLU:
        b = tl.full((C,),0.,tl.float32)
    for i in tl.static_range(0,K,C):
        j = i+c
        x = tl.load(X+j,j<K,0.).to(tl.float32)
        w = tl.load(W+p*K+j,j<K,0.).to(tl.float32)
        a += x*w
        if GLU:
            up = tl.load(W+(p+N)*K+j,j<K,0.).to(tl.float32)
            b += x*up
    value = tl.sum(a,axis=0)
    if GLU:
        gate = value.to(tl.bfloat16).to(tl.float32)
        other = tl.sum(b,axis=0).to(tl.bfloat16).to(tl.float32)
        value = gate*tl.sigmoid(gate)*other
    tl.store(O+p,value)


def stride(x,w,y,spec):
    kind,c,nw,order = spec
    glu = kind == "swiglu"
    n,k = w.shape
    if glu:
        n //= 2
    assert int(n*max(1,order)) < 2**31
    assert (order>0 and gcd(order,n)==1) or (order<0 and n%order==0)
    assert x.shape == (1,k) and y.shape == (1,n)
    assert x.is_contiguous() and w.is_contiguous() and y.is_contiguous()
    _stride[(n,)](x,w,y,n,k,c,glu,order,num_warps=nw)


def compare(name,base):
    weights = matrices(Path(os.environ["MODEL"]),name)
    n,k = weights[0].shape
    copies = len(weights)
    glu = name=="glu"
    kind = "swiglu" if glu else "mv"
    if glu:
        n //= 2
    xs = torch.randn((copies,1,k),device="cuda",dtype=torch.bfloat16)
    ys = xs.new_empty((copies,1,n))
    args = list(zip(xs.unbind(),weights,ys.unbind(),strict=True))
    def once(spec=None):
        op = (candidate if len(base)==3 else launch) if spec is None else stride
        def cycle():
            for i,w,o in args:
                op(i,w,o,(kind,*(base if spec is None else spec)))
        return median(t/copies for t in timing(cycle,5,3))

    once()
    ref = ys.clone().float()
    orders = [i for i in (3,5,7,9,11,13,17,21,23,29,31,33,41,59,63,65,87,103,117,127,
                           129,133,143,161,193,223,255,257,355,511,513,1023,1025) if gcd(i,n)==1]
    orders += [-i for i in range(16,min(2048,n)) if n%i==0]
    def trial(order):
        before = once()
        spec = (base[0],base[1],order)
        alt = once(spec)
        rel = ((ys.float()-ref).norm()/ref.norm()).item()
        assert rel < .002
        after = once()
        return dict(order=order,rel_l2=rel,before=before,us=alt,after=after,
                    gain=(before+after)/(2*alt)-1)
    result = [trial(i) for i in orders]
    top = sorted(result,key=lambda r:r["gain"],reverse=True)[:4]
    again = [[trial(row["order"]) for row in top] for _ in range(4)]
    print(json.dumps(dict(name=name,n=n,k=k,base=base,results=result,retest=again)),flush=True)


if __name__=="__main__":
    torch.manual_seed(805)
    torch.cuda.set_stream(torch.cuda.Stream())
    for name,spec in [("glu",(1024,8,64)),("wide",(1024,8,103)),("down",(8192,32,256,1)),
                      ("out",(2048,16,0,1)),("qkv",(1024,8,128)),("head",(1024,8,128))]:
        compare(name,spec)
