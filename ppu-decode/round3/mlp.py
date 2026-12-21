"""Replay 16 distinct BF16 MLPs from the local checkpoint in a single graph."""
import json
import os
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch
import triton
import triton.language as tl

from memory import timing
from swizzle import candidate


@triton.jit
def _act(X, Y, WIDTH:tl.constexpr, BLOCK:tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    gate = tl.load(X+i).to(tl.float32)
    up = tl.load(X+WIDTH+i).to(tl.float32)
    tl.store(Y+i,gate*tl.sigmoid(gate)*up)


def layers(root):
    idx = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    def weight(layer, name):
        key = f"model.language_model.layers.{layer}.mlp.{name}_proj.weight"
        with safe_open(root/idx[key], framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
            assert t.dtype == torch.bfloat16
            return t.cuda()
    return [(torch.cat([weight(i,'gate'),weight(i,'up')]), weight(i,'down'))
            for i in range(0,64,4)]


def run(suite, paths):
    x = torch.randn((len(paths),1,5120),device="cuda",dtype=torch.bfloat16)
    u = x.new_empty((1,34816))
    gates = x.new_empty((len(paths),1,17408))
    outputs = torch.empty_like(x)
    xrows, grows, orows = x.unbind(), gates.unbind(), outputs.unbind()

    def forward(variant):
        first, second = variant
        for (w,down),inp,act,out in zip(paths,xrows,grows,orows):
            if first and first[0]=="swiglu":
                candidate(inp,w,act,first)
            else:
                if first:
                    candidate(inp,w,u,first)
                else:
                    torch.mm(inp,w.T,out=u)
                _act[(17,)](u,act,17408,1024,num_warps=4)
            if second:
                candidate(act,down,out,second)
            else:
                torch.mm(act,down.T,out=out)

    forward((None,None))
    reference = outputs.float()
    act_ref = gates.float()
    for variant in suite:
        times = [ms/len(paths) for ms in timing(lambda:forward(variant),repeats=7,loops=3)]
        err = ((outputs.float()-reference).norm()/reference.norm()).item()
        act_err = ((gates.float()-act_ref).norm()/act_ref.norm()).item()
        assert err < .01 and act_err < .005
        print(json.dumps(dict(spec=variant, us=median(times), samples=times,
                              act_rel_l2=act_err, out_rel_l2=err,
                              act_diff=(act_ref!=gates).sum().item(),
                              out_diff=(reference!=outputs).sum().item())),flush=True)


if __name__ == "__main__":
    torch.manual_seed(2026)
    torch.cuda.set_stream(torch.cuda.Stream())
    weights = layers(Path(os.environ["MODEL"]))
    gate_specs = [None, ("mv",1024,8,64), ("swiglu",1024,16,0),
                  ("swiglu",1024,8,32), ("swiglu",1024,8,64), ("swiglu",1024,16,64)]
    down_specs = [None, ("mv",1024,4,256), ("mv",1024,8,256)]
    configs = [(a,b) for b in down_specs for a in gate_specs]
    run(configs + list(reversed(configs)), weights)
