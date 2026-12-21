import json
from statistics import median
import torch
from conv import conv_clear
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update


def bench(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    times = []
    for _ in range(5):
        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(100):
            graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)*10)
    return median(times)


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def test(transpose, block, warps):
    w = rand(10240,4)
    state = rand(4,3,10240).transpose(1,2) if transpose else rand(4,10240,3)
    other = state.clone()
    core = rand(1,48,128)
    for step, slot in enumerate([1,2,0,3,1,1,1,1,2,2,2,2,3,3,3,3]):
        x = rand(1,16480)
        y = x.clone()
        idx = torch.tensor([slot],device="cuda",dtype=torch.int32)
        def ref():
            core.zero_()
            causal_conv1d_update(x[:,:10240],state,w,None,"silu",
                                 conv_state_indices=idx,validate_data=False)
        def trial():
            conv_clear(y[:,:10240],other,w,idx,core,block,warps)
        ref()
        core.fill_(float("nan"))
        trial()
        assert torch.equal(state,other), step
        assert torch.equal(x,y), (step,(x!=y).sum().item())
        assert torch.count_nonzero(core).item() == 0
    print(json.dumps(dict(ds=not transpose, block=block, warps=warps,
                          steps=step+1, us=bench(trial), ref_us=bench(ref))),flush=True)


if __name__ == "__main__":
    torch.manual_seed(101)
    torch.cuda.set_stream(torch.cuda.Stream())
    for trans in (True,False):
        for n in (128,256,512,1024):
            for w in (1,2,4,8):
                test(trans, n, w)
