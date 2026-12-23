"""ZW810E G32 W4A16 投影。单份权重，解码阶段先做组内点积。"""

import ctypes
import os

import torch

from .aware4 import _scale

P = ctypes.c_void_p
# (N, K) -> 每个输出 tile 沿 K 并行计算的分片数。
# 元组的两列对应 M 为 2 至 8 行和 9 至 16 行。单行走独立的 mv 内核。
FIRST_SPLITS = {
    (34816, 5120): (1, 1),
    (5120, 17408): (16, 8),
    (16384, 5120): (4, 2),
    (14336, 5120): (4, 2),
    (5120, 6144): (4, 4),
}
# 轮换六份权重选参。
TUNED_SPLITS = {
    (34816, 5120): (1, 1),
    (5120, 17408): (8, 4),
    (16384, 5120): (2, 2),
    (14336, 5120): (2, 4),
    (5120, 6144): (8, 4),
}
SPLITS = FIRST_SPLITS if os.environ.get("INT4_MODE") == "first4" else TUNED_SPLITS


def load():
    lib = ctypes.CDLL(os.environ["INT4_DECODE_LIB"])
    lib.decode.argtypes = [P] * 7 + [ctypes.c_int] * 4 + [P]
    lib.unpack.argtypes = [P] * 3 + [ctypes.c_int] * 2 + [P]
    return lib


lib = load()


def repack(z, s):
    n, g = s.shape
    k = 32 * g
    if (n, k) not in SPLITS or z.shape != (n // 2, k):
        raise ValueError(f"未支持的 G32 投影 {n} × {k}")
    # 16 个输出通道、32 个输入通道构成一块。每个 lane 持有
    # 两个输出通道各 8 个无符号码，两个 K16 片段各占一个 uint32。
    codes = torch.cat([z & 15, z >> 4])
    w = (
        codes.view(n // 16, 4, 2, 2, g, 2, 4, 2, 2)
        .permute(0, 4, 3, 1, 6, 5, 8, 2, 7)
        .contiguous()
        .view(-1, 2)
    )
    packed = (w[:, 0] | (w[:, 1] << 4)).view_as(z)
    scales = s.view(n // 16, 16, g).transpose(1, 2).contiguous().view_as(s)
    return packed, scales


def unpack(z, s):
    n, g = s.shape
    y = torch.empty((n, g * 32), device=z.device, dtype=torch.bfloat16)
    status = lib.unpack(
        z.data_ptr(),
        s.data_ptr(),
        y.data_ptr(),
        n,
        g,
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"INT4 展开失败 {status}")
    return y


def run(x, z, s, inv):
    n, g = s.shape
    k = g * 32
    if (n, k) not in SPLITS or z.shape != (n // 2, k) or inv.shape != (k,):
        raise ValueError("权重、输入通道缩放和 G32 尺度形状不匹配")
    if (
        x.shape[-1] != k
        or x.dtype != torch.bfloat16
        or z.dtype != torch.uint8
        or s.dtype != torch.float16
        or inv.dtype != torch.float32
    ):
        raise ValueError("融合算子需要 BF16 输入、UINT8 打包权重、FP16 尺度和 FP32 逆缩放")
    if not x.is_cuda or not all(v.device == x.device and v.is_contiguous() for v in (z, s, inv)):
        raise ValueError("融合算子需要同卡、连续存储的权重和尺度")
    t = x.contiguous().view(-1, k)
    if t.data_ptr() % 8:
        t = t.clone()
    m = t.shape[0]
    if m > 16:
        tmp = torch.empty_like(t)
        _scale[(t.numel() // 256,)](t, inv, tmp, k, num_warps=2)
        return torch.nn.functional.linear(tmp, unpack(z, s))
    y = t.new_empty((m, n))
    if m == 0:
        return y
    splits = SPLITS[n, k][1 if m > 8 else 0]
    rows = 1 if m == 1 else 8 if m <= 8 else 16
    a = t.new_empty((rows, k))
    tmp = t.new_empty((rows * n * splits if m > 1 else 0,), dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    status = lib.decode(
        t.data_ptr(),
        inv.data_ptr(),
        a.data_ptr(),
        z.data_ptr(),
        s.data_ptr(),
        tmp.data_ptr(),
        y.data_ptr(),
        m,
        n,
        g,
        splits,
        stream,
    )
    if status:
        raise RuntimeError(f"INT4 Decode 失败 {status}")
    return y
