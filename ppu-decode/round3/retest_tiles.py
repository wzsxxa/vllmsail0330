"""Bracket each projection variant with the first-round striped kernel on actual weights."""
import json
import os
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch

from memory import timing
from swizzle import candidate
from tiles import launch


def matrices(root, name):
    index = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    def read(key):
        with safe_open(root/index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).cuda()
    if name == "head":
        w = read("lm_head.weight")
        return [w,w.clone()]
    locations,parts = {
        "glu": (0,["mlp.gate_proj","mlp.up_proj"]),
        "down": (0,["mlp.down_proj"]),
        "wide": (0,["linear_attn.in_proj_"+a for a in ["qkv","z","b","a"]]),
        "out": (0,["linear_attn.out_proj"]),
        "qkv": (3,["self_attn."+a+"_proj" for a in ["q","k","v"]]),
    }[name]
    values = []
    for layer in range(locations,64,4):
        t = [read(f"model.language_model.layers.{layer}.{part}.weight") for part in parts]
        values.append(torch.cat(t) if len(t)>1 else t[0])
    return values


def retest(name,base,specs):
    weights = matrices(Path(os.environ["MODEL"]),name)
    n,k = weights[0].shape
    copies = len(weights)
    x = torch.randn((copies,1,k),device="cuda",dtype=torch.bfloat16).unbind()
    kind = "swiglu" if name == "glu" else "mv"
    def target(x,w):
        z = torch.nn.functional.linear(x,w)
        if name != "glu":
            return z
        a,b = z.float().chunk(2,dim=-1)
        return (torch.nn.functional.silu(a)*b).bfloat16()
    ref = torch.stack([target(i,w) for i,w in zip(x,weights,strict=True)]).float()
    y = torch.empty_like(ref,dtype=torch.bfloat16)
    args = list(zip(x,weights,y.unbind(),strict=True))

    def once(spec):
        op = candidate if len(spec)==3 else launch
        def cycle():
            for i,w,o in args:
                op(i,w,o,(kind,*spec))
        times = [t/copies for t in timing(cycle,5,3)]
        rel = ((y.float()-ref).norm()/ref.norm()).item()
        assert rel < .002, (name,spec,rel)
        return dict(spec=spec,times=times,us=median(times),relative_l2=rel,
                    diff=(y!=ref).sum().item())

    once(base)
    once(base)
    for i in range(3):
        for s in (specs if i!=1 else specs[::-1]):
            before = once(base)
            alt = once(s)
            after = once(base)
            speed = (before["us"]+after["us"])*.5/alt["us"]-1
            print(json.dumps(dict(name=name,n=n,k=k,repeat=i,copies=copies,base=before,alt=alt,
                                  after=after,speed=speed)),flush=True)


if __name__=="__main__":
    torch.manual_seed(572)
    torch.cuda.set_stream(torch.cuda.Stream())
    retest("down",(1024,8,256),[(4096,32,256,1),(8192,32,256,1),(8192,32,128,1),
                                  (4096,16,256,1),(4096,32,0,1)])
    retest("glu",(1024,8,64),[(2048,16,0,1),(2048,16,32,1),(1024,16,0,1),
                                (2048,16,64,1),(1024,8,0,1)])
    retest("wide",(1024,8,32),[(4096,16,0,2),(4096,8,0,1),(2048,16,0,1),
                                (1024,8,160,1),(1024,8,103,1),(4096,16,0,1)])
    retest("out",(1024,8,128),[(2048,16,0,1),(1024,16,0,1),(2048,16,128,1),
                                 (2048,8,128,1),(4096,16,0,1)])
    retest("qkv",(1024,8,128),[(4096,16,0,2),(4096,8,0,1),(2048,16,0,1),
                                 (1024,8,512,1),(4096,16,0,1)])
    retest("head",(1024,8,128),[(4096,16,0,2),(4096,8,0,1),(2048,16,0,1),
                                  (1024,8,512,1),(4096,16,0,1)])
