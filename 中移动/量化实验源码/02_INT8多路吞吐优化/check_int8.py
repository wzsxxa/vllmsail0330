"""复测 INT8 矩阵乘法。轮换六份随机权重并按 JSON 行打印误差和计时。"""

import argparse
import json
import os
import statistics

from int8_lab.device import idle_card

SHAPES = [(34816, 5120), (5120, 17408), (16384, 5120), (5120, 6144), (14336, 5120)]


def measure():
    import torch
    from int8_lab import lowbit

    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(1222)
    for n, k in SHAPES:
        w = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.015625 for _ in range(6)]
        z = [lowbit.encode(v, 8, k) for v in w]
        for m in (4, 16, 128):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            trial(x, w, z)


def trial(x, w, z):
    import torch
    from int8_lab import intmm, lowbit

    n, k = w[-1].shape
    m = x.shape[0]
    ref = torch.nn.functional.linear(x, w[-1]).float()

    def test(t):
        def fn(i):
            if t == "bf":
                return torch.nn.functional.linear(x, w[i])
            if t == "a16":
                return lowbit.run(x, *z[i])
            return intmm.call(x, *z[i], t)

        def cycle():
            for i in range(len(w)):
                fn(i)

        rel = (fn(-1).float() - ref).norm() / ref.norm()
        if not rel < 0.1:
            raise ValueError((n, k, m, t, float(rel)))
        ts = [y / 6 for y in lowbit.timing(cycle, loops=2, repeats=5)]
        print(
            json.dumps(
                {
                    "n": n,
                    "k": k,
                    "m": m,
                    "t": t,
                    "us": statistics.median(ts),
                    "samples": ts,
                    "rel": rel.item(),
                }
            ),
            flush=True,
        )

    test("bf")
    test("a16")
    for bn in [32, 64, 128]:
        for bk in [128, 256]:
            for nw in [2, 4, 8]:
                if bn * bk > 16384 and nw < 4:
                    continue
                test((16 if m < 128 else 64, bn, bk, nw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=int, required=True)
    card = parser.parse_args().card
    if card < 0:
        parser.error("请指定空闲设备编号")
    with idle_card(card):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(card)
        measure()


if __name__ == "__main__":
    main()
