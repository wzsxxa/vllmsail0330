"""只在 BF16 eager 采集阶段记录投影输入，保留全序列各通道峰值及等间距的 32 行。"""

import os
from pathlib import Path

import torch

from .targets import target_layers


def start(model):
    raw = Path(os.environ["Z"]) / "raw"
    marker = raw / "switch"

    def hook(layer, name):
        def snap(module, args):
            if not marker.exists() or args[0].shape[0] < 256:
                return
            idx, length = map(int, marker.read_text().split())
            path = raw / f"{idx}-{layer}-{name}.cal"
            if path.exists():
                return
            x = args[0][:length]
            if x.shape[0] != length:
                raise RuntimeError(f"采集需要单次完整 Prefill，期望 {length} 行")
            sampled = x[:: length // 32].contiguous().cpu().clone()
            torch.save({"amax": x.abs().amax(0).cpu(), "test": sampled}, path)

        return snap

    for (layer, name), module in target_layers(model).items():
        module.register_forward_pre_hook(hook(layer, name))
