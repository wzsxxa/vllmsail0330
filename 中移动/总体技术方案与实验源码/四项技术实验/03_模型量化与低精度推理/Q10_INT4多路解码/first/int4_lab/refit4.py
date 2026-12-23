"""G32 加权尺度重估。保留原实验的 Triton 更新顺序与打包格式。"""

import torch
import triton
import triton.language as tl

from .lowbit import pack


@triton.jit
def _update(X, H, S, K: tl.constexpr):
    # 每个 program 计算同一行内的 8 个组，每组 32 个值。
    p = tl.program_id(0)
    u = tl.arange(0, 256)
    x = tl.reshape(tl.load(X + p * 256 + u), (8, 32))
    h = tl.reshape(tl.load(H + (p * 256 + u) % K), (8, 32))

    # X 已经包含通道缩放。先用组内峰值给出初始步长。
    s = tl.maximum(tl.max(tl.abs(x), axis=1) / 7.0, 1.0e-7)
    for it in tl.static_range(0, 3):
        # 符号与原权重相同，所以计算分子时只需要两个绝对值。
        z = tl.minimum(7.0, (tl.abs(x) / s[:, None] + 0.5).to(tl.int32).to(tl.float32))
        numerator = tl.sum(tl.abs(x) * z * h, axis=1)
        denominator = tl.sum(z * z * h, axis=1)
        fitted = numerator / tl.maximum(denominator, 1.0e-30)
        s = tl.where(denominator > 0, tl.maximum(fitted, 1.0e-7), s)
    tl.store(S + p * 8 + tl.arange(0, 8), s)


def calibrated(weight, d, h):
    """D 为逐输入通道的缩放系数，H 为逆缩放后激活的均方值。"""
    x = (weight.float() * d).contiguous()
    n, k = x.shape
    if k % 256 or n % 2 or d.shape != (k,) or h.shape != (k,):
        raise ValueError(f"不支持的重估形状 {x.shape}，D {d.shape}，H {h.shape}")
    scales = x.new_empty((n, k // 32), dtype=torch.float16)
    _update[(n * k // 256,)](x, h, scales, k, num_warps=4)

    # 以最终存储的 FP16 步长对原始缩放权重重新编码。
    q = (x.view(n, -1, 32) / scales.float()[:, :, None]).round().clamp(-7, 7)
    q = q.to(torch.int8).view(n, k)
    return pack(q), scales
