"""固定 G32、通道缩放与三轮尺度重估，按实验版本选择解码投影。"""

import os
from pathlib import Path

import torch

from . import aware4, refit4
from .targets import target_layers


@torch.inference_mode()
def convert(model, mode):
    if mode not in ("fit4", "first4", "fast4"):
        raise ValueError(mode)
    targets = target_layers(model)
    table = aware4.Calibration(Path(os.environ["INT4_CAL_DIR"]), os.environ["MODEL"])
    if table.alpha.keys() != targets.keys():
        raise ValueError("校准记录和投影清单不一致")
    if mode != "fit4":
        from .fast import repack

    for (layer_id, name), layer in targets.items():
        d = table.get(layer_id, name, "scale")
        h = table.get(layer_id, name, "weight")
        packed, scales = refit4.calibrated(layer.weight, d, h)
        if mode != "fit4":
            # 只修改码值和尺度的存放次序，不重新量化。
            packed, scales = repack(packed, scales)
        layer.weight.data = packed
        layer.register_buffer("zq_inv", d.reciprocal(), persistent=False)
        layer.register_buffer("zq_scale", scales, persistent=False)
    torch.cuda.empty_cache()


def install():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    original = UnquantizedLinearMethod.apply
    if os.environ["INT4_MODE"] in ("first4", "fast4"):
        from .fast import run as scaled_project
    else:
        scaled_project = aware4.apply

    @torch.library.custom_op("int4_lab::scaled_linear", mutates_args=())
    def scaled_linear(
        x: torch.Tensor, z: torch.Tensor, s: torch.Tensor, inv: torch.Tensor
    ) -> torch.Tensor:
        return scaled_project(x, z, s, inv).view(*x.shape[:-1], s.shape[0])

    @scaled_linear.register_fake
    def scaled_fake(x, z, s, inv):
        return x.new_empty((*x.shape[:-1], s.shape[0]))

    def apply(self, layer, x, bias=None):
        if not hasattr(layer, "zq_scale"):
            return original(self, layer, x, bias)
        if bias is not None or x.dtype != torch.bfloat16:
            raise ValueError("目标投影要求 BF16 输入且无偏置")
        return scaled_linear(x, layer.weight, layer.zq_scale, layer.zq_inv)

    UnquantizedLinearMethod.apply = apply
