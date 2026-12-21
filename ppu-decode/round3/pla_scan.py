"""Profile compiled GDN variants on 48 disjoint, in-place FP32 state slots."""
import itertools
import json
from statistics import median

import torch
from pla.decode import fused_sigmoid_gating_delta_rule_forward_k_last_packed as original
from pla.decode.private import fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable as tuned
from memory import timing


def execute(args, spec):
    if spec is None:
        return original(*args,False)
    return tuned(*args,*spec,False)


def inputs(n):
    def rand(*shape):
        return torch.randn((n,*shape),device="cuda",dtype=torch.bfloat16)
    qkv = rand(1,10240)
    ba = rand(1,96)
    b,a = ba.chunk(2,-1)
    alog,dt = rand(48).float(),rand(48)
    idx = torch.arange(n,device="cuda",dtype=torch.int32)
    offsets = torch.arange(2,device="cuda",dtype=torch.int32)
    state = torch.randn((n,48,128,128),device="cuda",dtype=torch.float32)
    out = torch.zeros((n,1,1,48,128),device="cuda",dtype=torch.bfloat16)
    args = [(qkv[i],a[i],b[i],alog[i],dt[i],1.,20.,128**-0.5,
             state,idx[i:i+1],out[i],True,offsets,False) for i in range(n)]
    return args,state,out


def main():
    torch.manual_seed(819)
    torch.cuda.set_stream(torch.cuda.Stream())
    args,state,out = inputs(49)
    slots = (0,1,2,47)
    before = state[list(slots)].clone()
    def check(spec):
        state[list(slots)] = before
        out.zero_()
        for i in slots:
            execute(args[i],spec)
        return state[list(slots)],out[list(slots)]
    ref_s,ref_o = check(None)
    assert torch.equal(ref_s[0],before[0]) and not ref_o[0].count_nonzero()
    def time(spec):
        def cycle():
            for item in args[1:]:
                execute(item,spec)
        return [t/48 for t in timing(cycle,7,40)]
    def measure(spec):
        try:
            s,o = check(spec)
        except (RuntimeError,ValueError) as err:
            return str(err).splitlines()[0][:170]
        state_diff = (ref_s!=s).sum().item()
        out_diff = (ref_o!=o).sum().item()
        assert torch.equal(s[0],before[0]) and not o[0].count_nonzero()
        times = time(spec)
        print(json.dumps(dict(spec=spec,us=median(times),times=times,state_diff=state_diff,
                              out_diff=out_diff,max_state_err=(s-ref_s).abs().max().item(),
                              max_out_err=(o-ref_o).abs().max().item())),flush=True)
        return None
    measure(None)
    rejected = []
    for spec in itertools.product([4,8,16,32,64,128],[1,2,4,8,16],[1,2,3,4],[1,2,3,4,6,8]):
        reason = measure(spec)
        if reason:
            rejected.append(reason)
    measure(None)
    print("skipped",len(rejected),rejected[:3])


if __name__=="__main__":
    main()
