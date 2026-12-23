"""在 vLLM 完成加载后转换权重并记录每个投影的多行计算路径。"""

import json
import os
from pathlib import Path

import torch

from . import adaptive, lowbit, smooth
from .targets import target_layers


@torch.inference_mode()
def convert(model, mode):
    if mode not in ("w8", "adapt", "adapt2"):
        raise ValueError(mode)
    targets = target_layers(model)
    table = None
    if mode != "w8":
        table = smooth.Calibration(os.environ["INT8_CAL_DIR"], os.environ["MODEL"])
        if table.alpha.keys() != targets.keys():
            raise ValueError("校准记录和投影清单不一致")
    records = []
    for (i, name), layer in targets.items():
        n, k = layer.weight.shape
        alpha = None if table is None else table.alpha[i, name]
        if alpha is not None:
            d = smooth.scale(table.get(i, name), layer.weight.float(), alpha)
            layer.register_buffer("zq_inv", d.reciprocal(), persistent=False)
            code, scales = lowbit.encode(layer.weight.float() * d, 8, k)
        else:
            code, scales = lowbit.encode(layer.weight, 8, k)
        layer.weight.data = code
        layer.register_buffer("zq_scale", scales, persistent=False)
        records.append(
            {
                "i": i,
                "name": name,
                "n": n,
                "k": k,
                "alpha": alpha,
                "multi": "W8A16" if alpha is None else "W8A8",
            }
        )
    output = Path(os.environ["OUTDIR"]) / "conversion.json"
    output.write_text(json.dumps({"mode": mode, "records": records}, indent=2))
    torch.cuda.empty_cache()


def install():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    original = UnquantizedLinearMethod.apply

    @torch.library.custom_op("int8_lab::packed_linear", mutates_args=())
    def packed_linear(x: torch.Tensor, z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        impl = "sep" if x.numel() // z.shape[1] > 64 else "auto"
        return lowbit.run(x, z, s, impl).view(*x.shape[:-1], s.shape[0])

    @packed_linear.register_fake
    def fake(x, z, s):
        return x.new_empty((*x.shape[:-1], s.shape[0]))

    @torch.library.custom_op("int8_lab::scaled_linear", mutates_args=())
    def scaled_linear(
        x: torch.Tensor, z: torch.Tensor, s: torch.Tensor, inv: torch.Tensor
    ) -> torch.Tensor:
        return adaptive.run(x, z, s, inv).view(*x.shape[:-1], s.shape[0])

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
