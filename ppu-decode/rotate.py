import torch, json, statistics
from gemv import launch
torch.manual_seed(42)
torch.cuda.set_stream(torch.cuda.Stream())
for n,k in [(5120,6144),(34816,5120),(5120,17408),(16384,5120),(14336,5120),(16480,5120)]:
    x=torch.randn((1,k),device='cuda',dtype=torch.bfloat16)
    weights=list(torch.randn((8,n,k),device='cuda',dtype=x.dtype).unbind())
    y=torch.empty((1,n),device='cuda',dtype=x.dtype)
    ref=x@weights[-1].T
    for spec in [None,'mv']+[(r,c,nw) for r in (1,2,4) for c in (512,1024) for nw in (2,4,8) if r*c//nw<=1024]:
        def cycle():
            for w in weights:
                if spec is None: torch.mm(x,w.T,out=y)
                elif spec=='mv': torch.mv(w,x[0],out=y[0])
                else: launch(x,w,y,spec)
        cycle()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): cycle()
        g.replay()
        times=[]
        for _ in range(5):
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(10): g.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b)*1000/80)
        print(json.dumps(dict(n=n,k=k,spec=spec,us=statistics.median(times),times=times,diff=(ref!=y).sum().item())),flush=True)
