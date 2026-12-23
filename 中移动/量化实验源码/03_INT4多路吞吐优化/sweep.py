"""在空闲卡上轮换六份权重，逐行输出 N K M tile数 split数 耗时(微秒)。"""

import argparse
import os
from itertools import pairwise
from tempfile import TemporaryDirectory

from int4_lab.device import build, check_idle, idle_card


def measure(library):
    import ctypes
    import statistics

    import torch
    from int4_lab import fast, lowbit

    torch.manual_seed(606)
    torch.cuda.set_stream(torch.cuda.Stream())
    call = ctypes.CDLL(library).decode
    call.argtypes = [fast.P] * 7 + [ctypes.c_int] * 5 + [fast.P]
    for n, k in fast.SPLITS:
        x = torch.randn((16, k), device="cuda", dtype=torch.bfloat16)
        inv = torch.rand((k,), device="cuda") + 0.25
        bs = [
            fast.repack(
                *lowbit.encode(
                    torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.015625, 32
                )
            )
            for _ in range(6)
        ]
        a = torch.empty_like(x)
        tmp = torch.empty((16 * 32 * n,), device="cuda", dtype=torch.float32)
        y = torch.empty((16, n), device="cuda", dtype=torch.bfloat16)
        for m in (8, 16):
            ref = fast.run(x[:m], *bs[-1], inv)
            for t in (1, 2, 4, 8):
                for spl in (1, 2, 4, 8, 16, 32):
                    if k // 32 % spl or n // 32 * spl % t:
                        continue
                    args = [
                        [v.data_ptr() for v in (x, inv, a, b, h, tmp, y)]
                        + [m, n, k // 32, spl, t, torch.cuda.current_stream().cuda_stream]
                        for b, h in bs
                    ]
                    if call(*args[-1]):
                        raise RuntimeError((n, k, m, t, spl))
                    error = float((ref.float() - y[:m].float()).norm() / ref.float().norm())
                    if not error < 0.001:
                        raise ValueError((n, k, m, t, spl, error))
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        for q in args:
                            if call(*q):
                                raise RuntimeError((n, k, m, t, spl))
                    ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
                    for e in ev:
                        for _ in range(2):
                            graph.replay()
                        e.record()
                    torch.cuda.synchronize()
                    print(
                        n,
                        k,
                        m,
                        t,
                        spl,
                        round(
                            statistics.median(
                                p.elapsed_time(u) * 1000 / 12 for p, u in pairwise(ev)
                            ),
                            2,
                        ),
                        flush=True,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=int, required=True)
    card = parser.parse_args().card
    if card < 0:
        parser.error("请指定空闲设备编号")
    with idle_card(card), TemporaryDirectory() as runtime:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(card)
        os.environ["INT4_MODE"] = "fast4"
        os.environ["INT4_DECODE_LIB"] = build(runtime, "fast4")
        library = build(runtime, "sweep")
        check_idle(card)
        measure(library)


if __name__ == "__main__":
    main()
