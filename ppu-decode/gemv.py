"""BF16 GEMV candidates for 810E, FP32 reduction, no weight conversion."""
import torch
import triton
import triton.language as tl


@triton.jit
def _dot(x, w, y, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
         C: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, C)
    acc = tl.full((R, C), 0., tl.float32)
    for i in tl.static_range(0, K, C):
        a = tl.load(x + i + cols)
        b = tl.load(w + rows[:, None] * K + i + cols[None, :])
        acc += a[None, :].to(tl.float32) * b.to(tl.float32)
    tl.store(y + rows, tl.sum(acc, axis=1))


def launch(x, w, y, spec):
    n, k = w.shape
    r, c, warps = spec
    assert k % c == n % r == 0
    _dot[(n//r,)](x, w, y, n, k, r, c, num_warps=warps)


def bench(fn):
    for _ in range(4):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(40):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/40


if __name__ == "__main__":
    import json
    import statistics
    torch.manual_seed(42)
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    for n, k in [(34816,5120),(5120,17408),(16384,5120),(5120,6144),(14336,5120)]:
        x = torch.randn((1,k), device='cuda', dtype=torch.bfloat16)
        w = torch.randn((n,k), device='cuda', dtype=torch.bfloat16)
        y = torch.empty((1,n), device='cuda', dtype=x.dtype)
        ref = torch.nn.functional.linear(x.float(),w.float())
        options = [None]+[(r,c,nw) for r in (1,2,4) for c in (512,1024)
                          for nw in (2,4,8) if r*c//nw <= 1024]
        for spec in options:
            fn = (lambda: torch.mm(x,w.T,out=y)) if not spec else lambda: launch(x,w,y,spec)
            us = statistics.median(bench(fn) for _ in range(3))
            err = ((y.float()-ref).norm()/ref.norm()).item()
            print(json.dumps(dict(n=n,k=k,spec=spec,us=us,rel_l2=err)),flush=True)
