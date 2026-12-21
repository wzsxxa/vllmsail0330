"""Benchmark one-query attention, changing only work partition and launch parameters."""
import json
from statistics import median
import torch
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from attn_tune import tune


def measure(graph):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(30):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / 30


def args():
    q = torch.randn((1,24,256), dtype=torch.bfloat16, device="cuda")
    kv = torch.randn((4,784,4,512), dtype=q.dtype, device=q.device)
    table = torch.tensor([[2,0,3,1]], dtype=torch.int32, device=q.device)
    k,v = kv.split(256, -1)
    scale = torch.ones((), device=q.device).expand(1,4)
    return dict(q=q, k=k, v=v, out=torch.empty_like(q),
                cu_seqlens_q=torch.tensor([0,1],dtype=torch.int32,device=q.device),
                seqused_k=torch.tensor([128],dtype=torch.int32,device=q.device),
                max_seqlen_q=1, max_seqlen_k=2048, softmax_scale=1/16,
                causal=True, window_size=(-1,-1), block_table=table, softcap=0,
                q_descale=None, k_descale=scale, v_descale=scale, seq_threshold_3D=1)


def workspace(param, segments):
    dims = (1,24,segments)
    param.update(num_par_softmax_segments=segments,
                 softmax_segm_output=torch.empty((*dims,256), device="cuda"),
                 softmax_segm_max=torch.empty(dims, device="cuda"),
                 softmax_segm_expsum=torch.empty(dims, device="cuda"))


def reference(p, length):
    table = p['block_table'][0].long()
    q = p["q"].view(4,6,256).float()
    k,v = [p[name].index_select(0,table).reshape(-1,4,256)[:length].transpose(0,1).float()
           for name in ("k","v")]
    score = torch.bmm(q,k.transpose(1,2))/16
    return torch.bmm(score.softmax(-1),v).reshape_as(p['q'])


def bench(fn, param, refs, spec):
    workspace(param, spec[0])
    fn(**param)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(**param)
    rows = {}
    for n,ref in refs.items():
        param["seqused_k"].fill_(n)
        g.replay()
        diff = param['out'].float() - ref
        rel = (diff.norm()/ref.norm()).item()
        assert rel < 0.012, (spec,n,rel)
        time = median(measure(g) for _ in range(5))
        rows[n] = [round(time,4),round(rel,6)]
    print(json.dumps(dict(spec=spec,rows=rows)),flush=True)


if __name__ == "__main__":
    torch.manual_seed(28)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_tf32 = False
    p = args()
    refs = {n:reference(p,n) for n in (48,96,176,240,320,784,785,1500,2048)}
    bench(unified_attention, p, refs, (16,16,4,4))
    for segments in (4,8,16,32):
        for tile in (16,32,64):
            for warps in (2,4,8):
                for reduction in (1,2,4,8):
                    bench(tune(unified_attention,tile,warps,reduction), p, refs,
                          (segments,tile,warps,reduction))
