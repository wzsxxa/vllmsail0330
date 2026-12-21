"""Can SwiGLU use a more efficient physical layout? Preserve every BF16 weight."""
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


@triton.jit
def _layout(X,W,O,PERM:tl.constexpr,C:tl.constexpr,PAIR:tl.constexpr):
    p = tl.program_id(0)
    if PERM > 0:
        p = (p % PERM) * (17408//PERM) + p//PERM
    elif PERM < 0:
        p = (p * (-PERM)) % 17408
    c = tl.arange(0,C)
    a = tl.full((C,),0.,tl.float32)
    b = tl.full((C,),0.,tl.float32)
    for i in tl.static_range(0,5120,C):
        col = i+c
        x = tl.load(X+col,col<5120,0.).to(tl.float32)
        addr = p*10240 + (col//PAIR)*2*PAIR + col%PAIR
        w = tl.load(W+addr,col<5120,0.).to(tl.float32)
        up = tl.load(W+addr+PAIR,col<5120,0.).to(tl.float32)
        a += x*w
        b += x*up
    gate = tl.sum(a,axis=0).to(tl.bfloat16).to(tl.float32)
    other = tl.sum(b,axis=0).to(tl.bfloat16).to(tl.float32)
    tl.store(O+p,gate*tl.sigmoid(gate)*other)


def trial(pair,weights,inputs,outputs,ref):
    def old():
        for x,w,y in zip(inputs,weights,outputs,strict=True):
            candidate(x,w,y,("swiglu",1024,8,64))
    repacked = [w.view(2,17408,5120//pair,pair).permute(1,2,0,3).contiguous() for w in weights]
    def benchmark(spec):
        c,nw,perm = spec
        def test():
            for x,w,y in zip(inputs,repacked,outputs,strict=True):
                _layout[(17408,)](x,w,y,perm,c,pair,num_warps=nw)
        def one(fn):
            return median(t/len(weights) for t in timing(fn,5,3))
        before = one(old)
        alt = one(test)
        observed = torch.stack(outputs).float()
        rel_l2 = ((observed-ref).norm()/ref.norm()).item()
        assert rel_l2 < .002
        after = one(old)
        return dict(spec=spec,rel_l2=rel_l2,us=alt,before=before,after=after,
                    gain=(before+after)/(2*alt)-1)
    scan = [benchmark((c,nw,perm)) for c,nw in [(1024,8),(1024,16),(2048,16)]
            for perm in (0,32,64,128,272,-133)]
    top = sorted(scan,key=lambda r:r["gain"],reverse=True)[:3]
    check = [[benchmark(r["spec"]) for r in top] for _ in range(3)]
    print(json.dumps(dict(pair=pair,scan=scan,retest=check)),flush=True)


if __name__ == "__main__":
    torch.manual_seed(914)
    torch.cuda.set_stream(torch.cuda.Stream())
    w = matrices(Path(os.environ["MODEL"]),"glu")
    x = torch.randn((len(w),1,5120),device="cuda",dtype=torch.bfloat16).unbind()
    out = x[0].new_empty((len(w),1,17408)).unbind()
    for i,a,o in zip(x,w,out,strict=True):
        candidate(i,a,o,("swiglu",1024,8,64))
    ref = torch.stack(out).float()
    for pair in (5120,1024,512,256,128,64):
        trial(pair,w,x,out,ref)
