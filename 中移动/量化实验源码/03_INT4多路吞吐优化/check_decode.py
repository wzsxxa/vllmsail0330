"""在指定空闲卡上核查首版或调优版 INT4 投影。

对五种投影做数值检查，随后轮换六份独立随机权重，用设备事件测量图重放时间。
打印 JSON 行，计时包含在线通道逆缩放和合并，不包含加载模型时的权重排布。
"""

import argparse
import json
import os
from itertools import pairwise
from statistics import median
from tempfile import TemporaryDirectory

from int4_lab.device import build, check_idle, idle_card


def timing(torch, project, weights):
    for weight in weights:
        project(weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for weight in weights:
            project(weight)
    graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    for event in events:
        event.record()
        for _ in range(3):
            graph.replay()
    torch.cuda.synchronize()
    return median(a.elapsed_time(b) for a, b in pairwise(events)) * 1000 / (3 * len(weights))


def trial(n, k, variant):
    import torch
    from int4_lab import aware4, fast, lowbit, refit4

    def normal(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    x = normal(128, k)
    d = torch.rand(k, device="cuda") + 0.25
    h = torch.rand_like(d)
    inv = d.reciprocal()
    weights = [normal(n, k) * 0.015625 for _ in range(6)]
    original = [refit4.calibrated(w, d, h) for w in weights]
    reordered = [fast.repack(*p) for p in original]
    z, s = original[0]
    b, a = reordered[0]
    assert torch.equal(fast.unpack(b, a), lowbit.decoded(z, s))
    assert torch.equal(s, a.view(n // 16, -1, 16).transpose(1, 2).reshape_as(s))
    q = torch.cat([(z & 15).int() - 8, (z >> 4).int() - 8])
    target = (q.view(n, k // 32, 32) * s.float()[:, :, None]).view(n, k)
    act = (x * inv).bfloat16()

    for m in [*range(18), 32, 64, 65, 128]:
        value = fast.run(x[:m], b, a, inv)
        assert value.shape == (m, n) and value.dtype == torch.bfloat16
        if not m:
            continue
        if m <= 16:
            expected = act[:m].float() @ target.T
        else:
            expected = torch.nn.functional.linear(act[:m], target.bfloat16())
        rel = float((value.float() - expected.float()).norm() / expected.float().norm())
        if not rel < 0.003:
            raise ValueError((n, k, m, rel))
        record = {"variant": variant, "n": n, "k": k, "m": m, "relative_l2": rel}
        if m in (1, 4, 8, 16, 128):
            inputs = x[:m]
            record["bf16_us"] = timing(
                torch, lambda w, inputs=inputs: torch.nn.functional.linear(inputs, w), weights
            )
            record["fit4_us"] = timing(
                torch, lambda p, inputs=inputs: aware4.apply(inputs, *p, inv), original
            )
            record[variant + "_us"] = timing(
                torch, lambda p, inputs=inputs: fast.run(inputs, *p, inv), reordered
            )
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=int, required=True)
    parser.add_argument("--variant", choices=("first4", "fast4"), default="fast4")
    args = parser.parse_args()
    card = args.card
    if card < 0:
        parser.error("请指定空闲设备编号")
    with idle_card(card), TemporaryDirectory() as runtime:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(card)
        os.environ["INT4_MODE"] = args.variant
        os.environ["INT4_DECODE_LIB"] = build(runtime, args.variant)
        check_idle(card)
        import torch
        from int4_lab.fast import SPLITS

        torch.cuda.set_stream(torch.cuda.Stream())
        torch.manual_seed(606)
        torch.backends.cuda.matmul.allow_tf32 = False
        for n, k in SPLITS:
            trial(n, k, args.variant)


if __name__ == "__main__":
    main()
