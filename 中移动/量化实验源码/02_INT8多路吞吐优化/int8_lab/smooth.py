"""拟合输入通道缩放。只用前四条序列的误差选择 alpha 和投影精度。"""

import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

ALPHAS = (0, 0.25, 0.4, 0.5, 0.6, 0.75)
MAX_ERROR = 0.035


def scale(a, w, alpha):
    if alpha == 0:
        return torch.ones_like(a)
    # Bound the transform on zero and near-zero channels.
    x = a.clamp(min=1e-5).pow(alpha) / w.abs().amax(0).clamp(min=1e-5).pow(1 - alpha)
    return (x / x.median().clamp(min=1e-6)).clamp(1.0 / 64, 64)


def policy(rows):
    """返回每个投影的 alpha。None 表示保持 W8A16，0 表示允许 W8A8 但不缩放。"""
    candidates = {}
    for row in rows:
        key = row["i"], row["name"]
        group = candidates.setdefault(key, {})
        alpha = row["alpha"]
        if alpha in group or not all(
            math.isfinite(row[k]) and row[k] >= 0 for k in ("fit8", "fit16")
        ):
            raise ValueError(f"投影 {key} 有重复的 alpha 或无效的校准误差")
        group[alpha] = row
    selected = {}
    for key, group in candidates.items():
        if group.keys() != set(ALPHAS):
            raise ValueError(f"投影 {key} 的候选指数不完整")
        best = min((group[a] for a in ALPHAS), key=lambda r: r["fit8"] + 0.25 * r["fit16"])
        selected[key] = best["alpha"] if best["fit8"] <= MAX_ERROR else None
    return selected


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_identity(model):
    return {k: digest(Path(model) / k) for k in ("config.json", "model.safetensors.index.json")}


class Calibration:
    def __init__(self, folder, model):
        folder = Path(folder)
        with (folder / "smooth.jsonl").open(encoding="utf-8") as f:
            self.alpha = policy(json.loads(line) for line in f if line.strip())
        path = folder / "calibration.safetensors"
        if digest(path) != (folder / "calibration.sha256").read_text().split()[0]:
            raise ValueError("校准统计文件与摘要不匹配")
        with safe_open(path, framework="pt", device="cpu") as f:
            if f.metadata() != model_identity(model):
                raise ValueError("校准统计和检查点的配置或分片索引不匹配")
            keys = f.keys()
            self.maxima = {k: f.get_tensor(k) for k in keys if k.endswith(".max")}

    def get(self, layer, name):
        return self.maxima[f"{layer}.{name}.max"].cuda().float()
