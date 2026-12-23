"""选取通道缩放指数，保存校准统计，前向时对激活做逆缩放。"""

import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from . import lowbit


def channel_stats(samples, alpha):
    d = samples.abs().mean(0).clamp(min=1.0e-4).pow(alpha)
    h = (samples / d).square().mean(0).clamp(min=1.0e-10)
    return d, h.contiguous()


def choose(rows):
    # 这里仅按前四条输入的 fit 排序。eval 来自另四条独立输入。
    best = {}
    for row in rows:
        key = row["i"], row["name"]
        if key not in best or row["fit"] < best[key]["fit"]:
            best[key] = row
    return {key: value["alpha"] for key, value in best.items()}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_identity(model):
    return {k: digest(Path(model) / k) for k in ("config.json", "model.safetensors.index.json")}


class Calibration:
    """读取原实验的 256 组统计向量。每个投影分别取 scale 和 weight。"""

    def __init__(self, folder, model):
        folder = Path(folder)
        with (folder / "aware.jsonl").open(encoding="utf-8") as f:
            self.alpha = choose(json.loads(line) for line in f if line.strip())
        path = folder / "calibration.safetensors"
        if digest(path) != (folder / "calibration.sha256").read_text().split()[0]:
            raise ValueError("校准统计文件与摘要不匹配")
        with safe_open(path, framework="pt", device="cpu") as f:
            if f.metadata() != model_identity(model):
                raise ValueError("校准统计和检查点的配置或分片索引不匹配")
            keys = f.keys()
            self.data = {key: f.get_tensor(key) for key in keys}

    def get(self, layer, name, kind):
        return self.data[f"{layer}.{name}.{kind}"].cuda().float()


@triton.jit
def _scale(X, A, Y, K: tl.constexpr):
    u = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(Y + u, tl.load(X + u) * tl.load(A + u % K))


def apply(x, code, scales, inv):
    inputs = x.contiguous().view(-1, code.shape[1])
    tmp = torch.empty_like(inputs)
    if inputs.numel():
        _scale[(inputs.numel() // 256,)](inputs, inv, tmp, inputs.shape[1], num_warps=2)
    return lowbit.run(tmp, code, scales)
