"""Low-bit matrix-vector and matrix-matrix paths for contiguous BF16 activations, TP1."""

import torch
import triton
import triton.language as tl


# n is the number of output channels. Packing across rows preserves contiguous K reads.
def encode(w, bits, g):
    n, k = w.shape
    assert bits in (4, 8) and n % 2 == k % g == 0
    x = w.float().view(n, -1, g)
    lim = 2 ** (bits - 1) - 1
    s = (x.abs().amax(-1) / lim).clamp(min=1e-7).half()
    z = (x / s.float()[..., None]).round().clamp_(-lim, lim).to(torch.int8).view(n, k)
    if bits == 4:
        z = (z[: n // 2] + 8).to(torch.uint8) | ((z[n // 2 :] + 8).to(torch.uint8) << 4)
    return z.contiguous(), s.contiguous()


def decoded(z, s):
    if z.dtype == torch.uint8:
        z = torch.cat([(z & 15).to(torch.int8) - 8, (z >> 4).to(torch.int8) - 8])
    return (z.view(*s.shape, -1).float() * s.float()[..., None]).flatten(1).bfloat16()


@triton.jit
def _mv(
    X,
    Z,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    P: tl.constexpr,
):
    # One program reduces a row or a pair of rows. Fold channel scales into the epilogue.
    pid = tl.program_id(0)
    T: tl.constexpr = N if B == 8 else N // 2
    n = pid % P * (T // P) + pid // P
    t = tl.arange(0, C)
    a = tl.full([C], 0.0, tl.float32)
    d = tl.full([C], 0.0, tl.float32)
    for j in tl.static_range(0, K, C):
        x = tl.load(X + j + t).to(tl.float32)
        z = tl.load(Z + n * K + j + t)
        if B == 8:
            w = z.to(tl.float32)
        else:
            w = (z & 15).to(tl.float32) - 8.0
            u = (z >> 4).to(tl.float32) - 8.0
        if G != K:
            s = tl.load(S + n * (K // G) + (j + t) // G).to(tl.float32)
            w *= s
            if B == 4:
                h = tl.load(S + (n + T) * (K // G) + (j + t) // G).to(tl.float32)
                u *= h
        a += w * x
        if B == 4:
            d += u * x
    y = tl.sum(a, 0)
    if G == K:
        y *= tl.load(S + n).to(tl.float32)
    tl.store(Y + n, y)
    if B == 4:
        v = tl.sum(d, 0)
        if G == K:
            v *= tl.load(S + n + T).to(tl.float32)
        tl.store(Y + n + T, v)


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
    B: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    a = tl.full((BM, BN), 0.0, tl.float32)
    d = tl.full((BM, BN), 0.0, tl.float32)
    for j in range(0, K, BK):
        k = j + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < M, 0.0)
        z = tl.load(Z + n[:, None] * K + k[None, :])
        if B == 8:
            w = z.to(tl.float32)
        else:
            w = (z & 15).to(tl.float32) - 8.0
            u = (z >> 4).to(tl.float32) - 8.0
        if G != K:
            s = tl.load(S + n * (K // G) + j // G).to(tl.float32)
            w *= s[:, None]
            if B == 4:
                h = tl.load(S + (n + N // 2) * (K // G) + j // G).to(tl.float32)
                u *= h[:, None]
        a = tl.dot(x, tl.trans(w.to(tl.bfloat16)), a)
        if B == 4:
            d = tl.dot(x, tl.trans(u.to(tl.bfloat16)), d)
    if G == K:
        a *= tl.load(S + n).to(tl.float32)[None, :]
        if B == 4:
            d *= tl.load(S + n + N // 2).to(tl.float32)[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], a, m[:, None] < M)
    if B == 4:
        tl.store(Y + m[:, None] * N + n[None, :] + N // 2, d, m[:, None] < M)


@triton.jit
def _unpack(
    Z, S, W, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr
):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(Z + k)
    a = tl.load(S + k // G).to(tl.float32)
    if B == 8:
        tl.store(W + k, a * z.to(tl.float32))
    else:
        b = tl.load(S + (k + (N * K // 2)) // G).to(tl.float32)
        tl.store(W + k, a * ((z & 15).to(tl.float32) - 8.0))
        tl.store(W + k + (N * K // 2), b * ((z >> 4).to(tl.float32) - 8.0))


def run(x, z, s, impl="auto", tune=None):
    n, k = s.shape[0], z.shape[1]
    g = k // s.shape[1]
    b = 4 if z.dtype == torch.uint8 else 8
    m = x.numel() // k
    y = x.new_empty((m, n))
    if m == 0:
        return y
    x = x.contiguous().view(m, k)
    if impl == "sep":
        w = x.new_empty((n, k))
        _unpack[(z.numel() // 1024,)](z, s, w, n, k, g, b, 1024)
        return torch.nn.functional.linear(x, w)
    if m == 1 and impl != "mm":
        p, c, nw = tune or (
            ({34816: 32, 16384: 256}.get(n, 128), 1024, 4)
            if b == 8
            else (1, 1024, 8 if k == 17408 else 4)
        )
        if k % 1024:
            c = 512
        assert z.shape[0] % p == k % c == 0
        _mv[(z.shape[0],)](x, z, s, y, n, k, g, b, c, p, num_warps=nw)
    else:
        bm, bn, bk, nw = tune or (min(64, max(16, triton.next_power_of_2(m))), 64, min(g, 128), 4)
        assert z.shape[0] % bn == g % bk == 0
        _mm[(z.shape[0] // bn, triton.cdiv(m, bm))](
            x, z, s, y, m, n, k, g, b, bm, bn, bk, num_warps=nw, num_stages=3
        )
    return y


def timing(call, loops=5, repeats=7):
    # Replay an entire rotation of matrices, measured with device events.
    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    times = []
    for i in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for j in range(loops):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / loops)
    return times
