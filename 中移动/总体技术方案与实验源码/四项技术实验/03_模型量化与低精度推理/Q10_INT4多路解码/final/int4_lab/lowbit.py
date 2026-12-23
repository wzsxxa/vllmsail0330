"""W4A16 组内量化及 Triton 前向。单行 GEMV、多行 GEMM、大批次先还原。"""

import torch
import triton
import triton.language as tl


def encode(w, group_size):
    """同一输出行内按输入列分组，打包时配对同一列的两个输出行。"""
    n, k = w.shape
    if n % 2 or k % group_size or group_size not in (32, 64):
        raise ValueError(f"无法以 {group_size} 项分组编码 {n} × {k} 的投影")
    groups = w.float().view(n, -1, group_size)
    scales = (groups.abs().amax(-1) / 7).clamp(min=1e-7).half()
    codes = (groups / scales.float()[..., None]).round().clamp_(-7, 7)
    return pack(codes.to(torch.int8).view(n, k)), scales.contiguous()


def pack(q):
    low, high = q.chunk(2, dim=0)
    return ((low + 8).to(torch.uint8) | ((high + 8).to(torch.uint8) << 4)).contiguous()


def decoded(z, s):
    q = torch.cat([(z & 15).to(torch.int8) - 8, (z >> 4).to(torch.int8) - 8])
    return (q.view(*s.shape, -1).float() * s.float()[..., None]).flatten(1).bfloat16()


@triton.jit
def _mv(X, Z, S, Y, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr, C: tl.constexpr):
    n = tl.program_id(0)
    t = tl.arange(0, C)
    a = tl.full([C], 0.0, tl.float32)
    b = tl.full([C], 0.0, tl.float32)
    for j in tl.static_range(0, K, C):
        x = tl.load(X + j + t).to(tl.float32)
        z = tl.load(Z + n * K + j + t)
        s0 = tl.load(S + n * (K // G) + (j + t) // G).to(tl.float32)
        s1 = tl.load(S + (n + N // 2) * (K // G) + (j + t) // G).to(tl.float32)
        w0 = ((z & 15).to(tl.float32) - 8.0) * s0
        w1 = ((z >> 4).to(tl.float32) - 8.0) * s1
        a += w0 * x
        b += w1 * x
    tl.store(Y + n, tl.sum(a, 0))
    tl.store(Y + n + N // 2, tl.sum(b, 0))


@triton.jit
def _mm(
    X,
    Z,
    S,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    a = tl.full((BM, BN), 0.0, tl.float32)
    b = tl.full((BM, BN), 0.0, tl.float32)
    for j in range(0, K, G):
        k = j + tl.arange(0, G)
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < M, 0.0)
        z = tl.load(Z + n[:, None] * K + k[None, :])
        s0 = tl.load(S + n * (K // G) + j // G).to(tl.float32)
        s1 = tl.load(S + (n + N // 2) * (K // G) + j // G).to(tl.float32)
        w0 = ((z & 15).to(tl.float32) - 8.0) * s0[:, None]
        w1 = ((z >> 4).to(tl.float32) - 8.0) * s1[:, None]
        a = tl.dot(x, tl.trans(w0.to(tl.bfloat16)), a)
        b = tl.dot(x, tl.trans(w1.to(tl.bfloat16)), b)
    index = m[:, None] * N + n[None, :]
    tl.store(Y + index, a, m[:, None] < M)
    tl.store(Y + index + N // 2, b, m[:, None] < M)


@triton.jit
def _unpack(Z, S, W, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(Z + k)
    second = k + N * K // 2
    s0 = tl.load(S + k // G).to(tl.float32)
    s1 = tl.load(S + second // G).to(tl.float32)
    tl.store(W + k, s0 * ((z & 15).to(tl.float32) - 8.0))
    tl.store(W + second, s1 * ((z >> 4).to(tl.float32) - 8.0))


def run(x, z, s):
    n, k = s.shape[0], z.shape[1]
    g = k // s.shape[1]
    m = x.numel() // k
    x = x.contiguous().view(m, k)
    if m > 64:
        w = x.new_empty((n, k))
        _unpack[(z.numel() // 1024,)](z, s, w, n, k, g, 1024)
        return torch.nn.functional.linear(x, w)
    y = x.new_empty((m, n))
    if m == 1:
        _mv[(z.shape[0],)](x, z, s, y, n, k, g, 1024, num_warps=8 if k == 17408 else 4)
    elif m > 1:
        bm = min(64, max(16, triton.next_power_of_2(m)))
        grid = (z.shape[0] // 64, triton.cdiv(m, bm))
        _mm[grid](x, z, s, y, m, n, k, g, bm, 64, num_warps=4, num_stages=3)
    return y
