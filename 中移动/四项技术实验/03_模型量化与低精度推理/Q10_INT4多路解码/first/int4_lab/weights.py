"""实现 INT4 对照和快速 Decode。只转换目标层，保留原始检查点及 BF16 KV Cache。"""

import os
from pathlib import Path

import torch

from . import aware4, lowbit, refit4
from .targets import target_layers

GROUP_SIZE = {"w4": 64, "g32": 32, "aware": 64, "fit4": 32, "fast4": 32}


@torch.inference_mode()
def convert(model, mode):
    group = GROUP_SIZE[mode]
    targets = target_layers(model)
    table = None
    if mode in ("aware", "fit4", "fast4"):
        table = aware4.Calibration(Path(os.environ["INT4_CAL_DIR"]), os.environ["MODEL"])
        if table.alpha.keys() != targets.keys():
            raise ValueError("校准记录和投影清单不一致")

    for (layer_id, name), layer in targets.items():
        w = layer.weight
        if table is None:
            packed, scales = lowbit.encode(w, group)
        else:
            d = table.get(layer_id, name, "scale")
            if mode in ("fit4", "fast4"):
                h = table.get(layer_id, name, "weight")
                packed, scales = refit4.calibrated(w, d, h)
            else:
                packed, scales = lowbit.encode(w.float() * d, group)
            # 输出保持 X @ W.T 的坐标约定。在线乘 1/d，加载时将 W 的列乘 d。
            layer.register_buffer("zq_inv", d.reciprocal(), persistent=False)
        if mode == "fast4":
            from .fast import repack

            packed, scales = repack(packed, scales)
        layer.weight.data = packed
        layer.register_buffer("zq_scale", scales, persistent=False)
    torch.cuda.empty_cache()


def install():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    original = UnquantizedLinearMethod.apply
    if os.environ["INT4_MODE"] == "fast4":
        from .fast import run as scaled_project
    else:
        scaled_project = aware4.apply

    @torch.library.custom_op("int4_lab::packed_linear", mutates_args=())
    def packed_linear(x: torch.Tensor, z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return lowbit.run(x, z, s).view(*x.shape[:-1], s.shape[0])

    @packed_linear.register_fake
    def fake(x, z, s):
        return x.new_empty((*x.shape[:-1], s.shape[0]))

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
        if hasattr(layer, "zq_inv"):
            return scaled_linear(x, layer.weight, layer.zq_scale, layer.zq_inv)
        return packed_linear(x, layer.weight, layer.zq_scale)

    UnquantizedLinearMethod.apply = apply
