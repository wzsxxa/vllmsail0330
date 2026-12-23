"""对通过误差筛选的投影执行单行 W8A16 或多行 W8A8。"""

import os

import torch
import triton
import triton.language as tl

from . import intmm, lowbit


@triton.jit
def _prep(X, Inv, Q, A, K: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0)
    k = tl.arange(0, BK)
    x = tl.load(X + m * K + k, k < K, 0.0).to(tl.float32) * tl.load(Inv + k, k < K, 0.0)
    s = tl.maximum(tl.max(tl.abs(x), 0) / 127.0, 1.0e-12)
    q = (x / s + tl.where(x < 0, -0.5, 0.5)).to(tl.int32)
    tl.store(Q + m * K + k, q, k < K)
    tl.store(A + m, s)


@triton.jit
def _single(X, Z, S, Inv, Y, N: tl.constexpr, K: tl.constexpr, P: tl.constexpr):
    p = tl.program_id(0)
    n = p % P * (N // P) + p // P
    j = tl.arange(0, 1024)
    a = tl.full((1024,), 0.0, tl.float32)
    for off in tl.static_range(0, K, 1024):
        k = j + off
        x = tl.load(X + k).to(tl.float32) * tl.load(Inv + k)
        a += x * tl.load(Z + n * K + k).to(tl.float32)
    tl.store(Y + n, tl.sum(a, 0) * tl.load(S + n).to(tl.float32))


@triton.jit
def _once(X, Inv, Y, K: tl.constexpr):
    k = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(Y + k, tl.load(X + k).to(tl.float32) * tl.load(Inv + k))


def run(x, z, s, inv):
    n, k = z.shape
    x = x.contiguous().view(-1, k)
    m = x.shape[0]
    y = x.new_empty((m, n))
    if m == 0:
        return y
    # 单行仍保留 BF16 输入。第二版把逆缩放从各输出行内提到点积之前。
    if m == 1:
        if os.environ["INT8_MODE"] == "adapt2":
            u = torch.empty_like(x)
            _once[(k // 256,)](x, inv, u, k, num_warps=2)
            return lowbit.run(u, z, s)
        _single[(n,)](x, z, s, inv, y, n, k, {34816: 32, 16384: 256}.get(n, 128), num_warps=4)
        return y
    # 多行只对通过校准筛选的投影动态量化激活。
    a = x.new_empty((m,), dtype=torch.float32)
    q = x.new_empty((m, k), dtype=torch.int8)
    _prep[(m,)](x, inv, q, a, k, triton.next_power_of_2(k), num_warps=16)
    if m <= 16:
        bm, bn, bk, nw = 16, 64 if n in (34816, 14336) else 32, 256, 4 if n == 34816 else 2
    else:
        bm, bn, bk, nw = 64, 128, 128, 4
    intmm._imm[(n // bn, triton.cdiv(m, bm))](
        q, z, a, s, y, m, n, k, bm, bn, bk, num_warps=nw, num_stages=3
    )
    return y
