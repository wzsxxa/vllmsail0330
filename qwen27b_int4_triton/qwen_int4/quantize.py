"""加载阶段。把每个目标投影的 BF16 权重变成打包的 INT4 权重和 FP16 尺度。"""

import re

import torch

GROUP_SIZE = 64


def pack_int4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] → packed[N/2, K] 和 scales[N, K/64]。"""
    n, k = weight.shape
    if n % 2 or k % GROUP_SIZE:
        raise ValueError(f"需要偶数行且列数能被 {GROUP_SIZE} 整除，收到 {n} × {k}")

    # 1. 每个输出行独立分组。组内 64 个权重共享一个步长。
    groups = weight.float().reshape(n, k // GROUP_SIZE, GROUP_SIZE)
    scales = (groups.abs().amax(dim=2) / 7).clamp(min=1e-7).half()

    # 2. 用实际要保存的 FP16 尺度计算整数，避免编码和解码使用不同步长。
    q = (groups / scales.float().unsqueeze(-1)).round().clamp_(-7, 7)
    q = q.to(torch.int8).view(n, k)

    # 3. 同一列的第 r 行放低四位，第 r + N/2 行放高四位。
    #    q ∈ [-7, 7]，加 8 后变成 [1, 15]，每个数恰好放进四位。
    low = (q[: n // 2] + 8).to(torch.uint8)
    high = (q[n // 2 :] + 8).to(torch.uint8)
    packed = low | (high << 4)
    return packed.contiguous(), scales.contiguous()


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


@torch.inference_mode()
def convert_model(model: torch.nn.Module) -> None:
    targets = target_layers(model)
    for (i, name), layer in targets.items():
        packed, scales = pack_int4(layer.weight)
        # 保留 vLLM 的参数对象，只替换数据。尺度跟随模块驻留在同一设备上。
        layer.weight.data = packed
        layer.register_buffer("int4_scales", scales, persistent=False)
        if i == 0:
            print(
                f"[INT4] layer 0 {name}  uint8 {tuple(packed.shape)}  "
                f"float16 scales {tuple(scales.shape)}",
                flush=True,
            )

    torch.cuda.empty_cache()
    print(f"[INT4] 已转换 {len(targets)} 个投影，每组 {GROUP_SIZE} 个权重", flush=True)
