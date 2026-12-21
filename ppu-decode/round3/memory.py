"""Independent BF16 read/reduction/GEMV tests using a graph and eight distinct matrices."""
import json
import torch
import triton
import triton.language as tl
from statistics import median


@triton.jit
def _read(W, Y, BLOCK: tl.constexpr, CG: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0,BLOCK)
    if CG:
        val = tl.load(W+i,cache_modifier=".cg")
    else:
        val = tl.load(W+i)
    tl.store(Y+pid,tl.sum(val.to(tl.float32),axis=0))


@triton.jit
def _mv(X, W, Y, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
        CG: tl.constexpr, PERM: tl.constexpr, SPLIT: tl.constexpr):
    p = tl.program_id(0)
    if PERM:
        p = (p % PERM) * ((N//R)//PERM) + p//PERM
    r = p * R + tl.arange(0,R)
    c = tl.arange(0,C)
    a = tl.full((R,C),0.,tl.float32)
    b = tl.full((R,C),0.,tl.float32)
    for i in tl.static_range(0,K,C):
        ptr = W+r[:,None]*K+(c[None,:]+i)
        if CG:
            w = tl.load(ptr,cache_modifier=".cg")
        else:
            w = tl.load(ptr)
        x = tl.load(X+c+i)
        tmp = w.to(tl.float32)*x[None,:].to(tl.float32)
        if SPLIT and (i//C)%2 == 1:
            b += tmp
        else:
            a += tmp
    tl.store(Y+r,tl.sum(a+b,axis=1))


def timing(fn, repeats=7, loops=6):
    # Capture a cycle that exceeds L2. Never time compilation.
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    times = []
    for _ in range(repeats):
        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(loops):
            g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)*1000/loops)
    return times


def test(n,k):
    copies = 8
    x = torch.randn((1,k), device="cuda",dtype=torch.bfloat16)
    w = torch.randn((copies,n,k),device=x.device,dtype=x.dtype)
    out = torch.empty((1,n),device=x.device,dtype=x.dtype)
    scratch = torch.empty(n*k//256,device=x.device,dtype=torch.float32)
    reference = torch.nn.functional.linear(x,w[-1])
    def record(kind, spec, func, weights=w):
        def cycle():
            for a in weights.unbind():
                func(a)
        times = [t/copies for t in timing(cycle)]
        diff = None
        if kind != "read":
            diff = (reference != out).sum().item()
            assert (out.float()-reference.float()).norm()/reference.float().norm() < 0.001
        print(json.dumps(dict(n=n,k=k,kind=kind,spec=spec,diff=diff,
                              us=median(times),gb_s=n*k*.002/median(times),
                              times=times)), flush=True)
    def mm(a):
        torch.mm(x, a.T, out=out)
    record('mm',0,mm)
    if k==5120:
        for size in (1024,2048,4096,8192,16384):
            for nw in (2,4,8,16):
                if size//nw>1024:
                    continue
                for cg in (False,True):
                    record("read",[size,nw,cg],lambda a:
                           _read[(n*k//size,)](a,scratch,size,cg,num_warps=nw))
    for pad in (8,16,32,64,128,256,512):
        padded = torch.empty((copies,n,k+pad),device=x.device,dtype=x.dtype)[:,:,:k]
        padded.copy_(w)
        record("mm",pad,mm,padded)
        del padded
    record('mm',0,mm)
    for r,c,nw in ((1,1024,2),(1,1024,4),(1,1024,8),(2,512,4),(2,1024,4),(2,1024,8)):
        for cg in (False,True):
            for perm in (0,8,64):
                for split in (False,True):
                    record("mv",[r,c,nw,cg,perm,split],lambda a:
                           _mv[(n//r,)](x,a,out,n,k,r,c,cg,perm,split,num_warps=nw))
    record('mm',0,mm)


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(205)
    for shape in [(34816,5120),(5120,17408),(5120,6144)]:
        test(*shape)
