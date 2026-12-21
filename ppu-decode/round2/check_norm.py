import json
from statistics import median
import torch
from norm import residual, gated


def measure(fn):
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(64):
            fn()
    g.replay()
    ms = []
    for _ in range(7):
        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(12):
            g.replay()
        b.record()
        b.synchronize()
        ms.append(a.elapsed_time(b)*1000/768)
    return median(ms)


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def check(kind, chunks, warp_list):
    eps = 1e-6
    batch = 256
    if kind == "rms":
        x,r,w = rand(batch,5120),rand(batch,5120),rand(5120)
        a = x.float() + r.float()
        factor = w.float() + 1
    else:
        x,w = rand(batch,48,128),rand(128)
        z = rand(batch,16480)[:,10240:16384].view(batch,48,128)
        a = x.float()
        factor = w.float()
    y,s = torch.empty_like(x),torch.empty_like(x)
    ref = a * torch.rsqrt((a*a).mean(dim=-1,keepdim=True)+eps) * factor
    if kind != "rms":
        ref *= torch.nn.functional.silu(z.float())
    for chunk in chunks:
        for nw in warp_list:
            def launch(n=1):
                if kind == "rms":
                    residual(x[:n], r[:n], w, y[:n], s[:n], eps, chunk, nw)
                else:
                    gated(x[:n], z[:n], w, y[:n], eps, chunk, nw)
            launch(batch)
            if kind == "rms":
                assert torch.equal(s,a.bfloat16())
            err = ((y.float()-ref).norm()/ref.norm()).item()
            assert err < 0.002, (kind,chunk,nw,err)
            diff = (y != ref.bfloat16()).sum().item()
            print(json.dumps(dict(kind=kind,chunk=chunk,warps=nw,us=measure(launch),
                                  rel_l2=err,diff=diff,n=y.numel())),flush=True)


if __name__ == "__main__":
    torch.manual_seed(838)
    torch.cuda.set_stream(torch.cuda.Stream())
    check("rms",[256,512,1024,2048,4096,8192],[4,8,16,32])
    check("gate",[1,2,4,8,16],[1,2,4,8])
