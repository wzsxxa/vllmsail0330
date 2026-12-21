"""Alternate the distinct projection shapes instead of timing a single repeated GEMV."""
import json
import os
from pathlib import Path
from statistics import median

import torch

from memory import timing
from retest_tiles import matrices
from swizzle import candidate
from stride import stride
from tiles import launch


def compare():
    root = Path(os.environ["MODEL"])
    weights = {key:matrices(root,key) for key in ("glu","down","wide","qkv","out")}
    n = len(weights["glu"])
    def rand(k):
        return torch.randn((1,k),device="cuda",dtype=torch.bfloat16)
    xx = [rand(5120) for _ in range(n)]
    aa = [rand(6144) for _ in range(n)]
    gate = rand(17408)
    residue = rand(5120)
    out = torch.empty((n,1,5120),device="cuda",dtype=torch.bfloat16)
    proj = [rand(14336 if i%4==3 else 16480) for i in range(n)]
    base = dict(glu=(1024,8,64),down=(1024,8,256),wide=(1024,8,32),
                out=(1024,8,128),qkv=(1024,8,128))
    def once(options):
        def run(name,x,y,i):
            spec = options[name]
            op = launch if len(spec)==4 else (stride if spec[2]<0 else candidate)
            if op == stride:
                spec = (*spec[:2],-spec[2])
            op(x,weights[name][i],y,("swiglu" if name=="glu" else "mv",*spec))
        def forward():
            for i in range(n):
                run("qkv" if i%4==3 else "wide",xx[i],proj[i],i)
                run("out",aa[i],residue,i)
                run("glu",residue,gate,i)
                run("down",gate,out[i],i)
        return median(t/n for t in timing(forward,5,3))

    once(base)
    ref = [t.clone() for t in proj+[out]]
    def trial(updates):
        before = once(base)
        us = once(base|updates)
        changed = [int((a!=b).sum()) for a,b in zip(ref,proj+[out],strict=True)]
        rel = ((out.float()-ref[-1]).norm()/ref[-1].float().norm()).item()
        assert rel < .002
        after = once(base)
        return dict(params=updates,before=before,us=us,after=after,rel_l2=rel,
                    changes=sum(changed),gain=(before+after)/(2*us)-1)

    search = {
        "glu":[(1024,8,p) for p in (16,17,32,34,68,128,136,256,544)]+[(2048,16,32,1)],
        "out":[(1024,8,p) for p in (32,40,64,80,160,256,320)]+[(2048,16,0,1)],
        "down":[(1024,nw,p) for p in (32,64,80,128,160,256,320,512,-133) for nw in (4,8)]
               + [(8192,32,256,1),(8192,32,-133),(4096,32,256,1)],
        "wide":[(1024,8,p) for p in (16,20,40,80,103,160,206,412)],
        "qkv":[(1024,8,p) for p in (64,112,224,448,512)],
    }
    best = {}
    for key,configs in search.items():
        rows = [trial({key:params}) for params in configs]
        top = sorted(rows,key=lambda r:r["gain"],reverse=True)[:3]
        retest = [[trial(row["params"]) for row in top] for _ in range(5)]
        # Limit the proposed permutation to data-equivalent candidates.
        eligible = [group for group in zip(*retest) if all(r["changes"]==0 for r in group)]
        if eligible:
            best_group = max(eligible,key=lambda group:median(row["gain"] for row in group))
            if median(row["gain"] for row in best_group)>.0001:
                best.update(best_group[0]["params"])
        print(json.dumps(dict(name=key,scan=rows,retest=retest)),flush=True)
    joint = [trial(best) for _ in range(10)]
    print(json.dumps(dict(name="joint",params=best,rows=joint)),flush=True)


if __name__=="__main__":
    torch.manual_seed(572)
    torch.cuda.set_stream(torch.cuda.Stream())
    compare()
