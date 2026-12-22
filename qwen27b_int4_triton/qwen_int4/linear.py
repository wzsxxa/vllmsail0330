"""前向入口。vLLM 的线性层调用 quant_method.apply(layer, x, bias)。"""

from functools import cache

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from .kernels import launch


@torch.library.custom_op("qwen_int4::linear", mutates_args=())
def int4_linear(
    x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    # vLLM 传入 [..., K]。内核统一计算二维矩阵，返回时还原前面的维度。
    rows = x.contiguous().view(-1, packed.shape[1])
    y = launch(rows, packed, scales)
    return y.view(*x.shape[:-1], scales.shape[0])


@int4_linear.register_fake
def _output_shape(x, packed, scales):
    # 图编译只需要输出的形状和类型。输出列数是 N，不能用 packed 的 N/2。
    return x.new_empty((*x.shape[:-1], scales.shape[0]))


@cache
def install() -> None:
    """仅在当前 Worker 进程安装一次，保留其他线性层的原实现。"""
    original_apply = UnquantizedLinearMethod.apply

    def apply(self, layer, x, bias=None):
        if not hasattr(layer, "int4_scales"):
            return original_apply(self, layer, x, bias)
        if bias is not None or x.dtype != torch.bfloat16:
            raise TypeError("INT4 投影仅支持 BF16 输入和无偏置线性层")
        if x.shape[-1] != layer.weight.shape[1]:
            raise ValueError("激活的末维和权重的输入宽度不一致")
        return int4_linear(x, layer.weight, layer.int4_scales)

    UnquantizedLinearMethod.apply = apply
