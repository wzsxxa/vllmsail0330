"""64 层中待转换的 256 个投影。"""

import re

import torch

# vLLM 完成拼接后的物理投影，形状顺序为 (输出宽度 N, 输入宽度 K)。
MLP = {
    "mlp.gate_up_proj": (34816, 5120),
    "mlp.down_proj": (5120, 17408),
}
LINEAR_ATTN = {
    "linear_attn.in_proj_qkvz": (16384, 5120),
    "linear_attn.out_proj": (5120, 6144),
}
FULL_ATTN = {
    "self_attn.qkv_proj": (14336, 5120),
    "self_attn.o_proj": (5120, 6144),
}


def target_layers(model: torch.nn.Module) -> dict:
    """核对全部 64 层再开始改权重。每层有两个 MLP 投影和两个注意力投影。"""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    expected = {}
    for i in range(64):
        attention = FULL_ATTN if i % 4 == 3 else LINEAR_ATTN
        for name, shape in (MLP | attention).items():
            expected[i, name] = shape

    targets = {}
    for path, layer in model.named_modules():
        match = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", path)
        if not match:
            continue
        key = int(match[1]), match[2]
        if key not in expected:
            continue
        if key in targets:
            raise ValueError(f"投影重复匹配 {path}")
        if not isinstance(layer.quant_method, UnquantizedLinearMethod):
            raise TypeError(f"{path} 没有使用预期的 vLLM 线性层实现")
        if tuple(layer.weight.shape) != expected[key] or layer.bias is not None:
            raise ValueError(f"{path} 需要无偏置的单卡投影，权重形状应为 {expected[key]}")
        if layer.weight.dtype != torch.bfloat16 or layer.weight.requires_grad:
            raise TypeError(f"{path} 需要无梯度的 BF16 推理权重")
        targets[key] = layer

    missing = expected.keys() - targets.keys()
    if missing:
        raise ValueError(f"缺少 {len(missing)} 个目标投影，首个为 {min(missing)}")
    return targets
