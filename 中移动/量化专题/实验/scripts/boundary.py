"""Confirm routing edges for the 64-row tile and decoded output fidelity."""
import os,json,torch,statistics,lowbit
from micro import SHAPES
torch.manual_seed(1017)
torch.cuda.set_stream(torch.cuda.Stream())
torch.backends.cuda.matmul.allow_tf32=False
with open("results/boundary.jsonl","x") as f:
    for n,k in SHAPES:
        for b,g in ((8,k),(4,64)):
            w=[lowbit.encode(torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*.015625,b,g) for j in range(6)]
            ref=lowbit.decoded(*w[-1]).float()
            for m in [0,2,15,16,17,32,63,64,65,96,127,129]:
                x=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
                t=x.float()@ref.T
                for kind in ('auto','sep'):
                    def run():
                        for z,s in w: lowbit.run(x,z,s,kind)
                    out=lowbit.run(x,*w[-1],kind);assert out.shape==t.shape
                    rel=float((out.float()-t).norm()/t.norm().clamp(min=1.e-12))
                    assert rel<.01
                    ts=[q/6 for q in lowbit.timing(run,loops=2,repeats=5)] if m else [0.]
                    print(json.dumps(dict(n=n,k=k,m=m,bits=b,mode=kind,rel=rel,us=statistics.median(ts),times=ts)),file=f,flush=True)
            print(n,k,b,flush=True)
