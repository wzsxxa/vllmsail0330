"""W4A16 前向。每次只解开当前计算块用到的四位权重。"""

import torch
import triton
import triton.language as tl

from .quantize import GROUP_SIZE

# 仅在每种内核首次下发时提示一次。预热也可能触发这里。
_reported = set()


@triton.jit
def _split_byte(packed):
    # 对应 pack_int4 中的 low | (high << 4)，取出后减去编码偏移 8。
    low = (packed & 15).to(tl.float32) - 8.0
    high = (packed >> 4).to(tl.float32) - 8.0
    return low, high


@triton.jit
def _gemv(
    X, P, S, Y,
    N: tl.constexpr, K: tl.constexpr, G: tl.constexpr, BK: tl.constexpr,
):
    # M = 1。每个 program 处理同一个打包行中的两个输出通道。
    row = tl.program_id(0)
    other = row + N // 2
    offsets = tl.arange(0, BK)
    acc_low = tl.full((BK,), 0.0, tl.float32)
    acc_high = tl.full((BK,), 0.0, tl.float32)

    for start in tl.static_range(0, K, BK):
        k = start + offsets
        x = tl.load(X + k).to(tl.float32)
        packed = tl.load(P + row * K + k)
        low, high = _split_byte(packed)

        # 一个字节共用同一个 x[k]，但两个输出通道各有独立的尺度。
        s_low = tl.load(S + row * (K // G) + k // G).to(tl.float32)
        s_high = tl.load(S + other * (K // G) + k // G).to(tl.float32)
        acc_low += (low * s_low) * x
        acc_high += (high * s_high) * x

    tl.store(Y + row, tl.sum(acc_low, axis=0))
    tl.store(Y + other, tl.sum(acc_high, axis=0))


@triton.jit
def _gemm(
    X, P, S, Y, M,
    N: tl.constexpr, K: tl.constexpr, G: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # M > 1。每个 program 写两块 [BM, BN]，分别落在输出的前半和后半。
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    other = cols + N // 2
    acc_low = tl.full((BM, BN), 0.0, tl.float32)
    acc_high = tl.full((BM, BN), 0.0, tl.float32)

    # 沿 K 每次恰好处理一组。每个权重行只需读一个尺度，再广播到 G 列。
    for start in range(0, K, G):
        k = start + tl.arange(0, G)
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < M, 0.0)
        packed = tl.load(P + cols[:, None] * K + k[None, :])
        low, high = _split_byte(packed)
        s_low = tl.load(S + cols * (K // G) + start // G).to(tl.float32)
        s_high = tl.load(S + other * (K // G) + start // G).to(tl.float32)

        # 解码后的局部权重块转 BF16。矩阵乘的累加器保持 FP32。
        w_low = (low * s_low[:, None]).to(tl.bfloat16)
        w_high = (high * s_high[:, None]).to(tl.bfloat16)
        acc_low = tl.dot(x, tl.trans(w_low), acc_low)
        acc_high = tl.dot(x, tl.trans(w_high), acc_high)

    tl.store(Y + rows[:, None] * N + cols[None, :], acc_low, rows[:, None] < M)
    tl.store(Y + rows[:, None] * N + other[None, :], acc_high, rows[:, None] < M)


def launch(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """X[M, K]、P[N/2, K]、S[N, K/64] → Y[M, N]。"""
    m, k = x.shape
    n = scales.shape[0]
    if packed.shape != (n // 2, k) or scales.shape != (n, k // GROUP_SIZE):
        raise ValueError("打包权重或尺度形状与 INT4 G64 布局不一致")
    # 六类目标投影都满足这两个整除条件。内核只需给 M 的尾块加掩码。
    if k % 1024 or n % 128:
        raise ValueError(f"内核不支持 N={n}, K={k}")

    y = x.new_empty((m, n))
    if m == 0:
        return y
    if m == 1:
        kernel = "_gemv"
        _gemv[(n // 2,)](
            x, packed, scales, y, n, k, GROUP_SIZE, 1024,
            num_warps=8 if k == 17408 else 4,
        )
    else:
        kernel = "_gemm"
        bm = min(64, max(16, triton.next_power_of_2(m)))
        bn = 64
        grid = (n // 2 // bn, triton.cdiv(m, bm))
        _gemm[grid](
            x, packed, scales, y, m, n, k, GROUP_SIZE, bm, bn,
            num_warps=4, num_stages=3,
        )
    if kernel not in _reported:
        print(f"[INT4] 首次下发 {kernel}  M={m} N={n} K={k}", flush=True)
        _reported.add(kernel)
    return y
