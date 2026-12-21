"""只合并 Qwen3.8-27B 的 GDN 输入投影。适用单卡、BF16、固定权重。"""
import inspect
import textwrap

import torch
from vllm.v1.worker.gpu_worker import Worker


def install_packed_forward(gdn_type):
    """在模型构造之前替换 forward_cuda 中的两行，其余代码沿用容器版本。"""
    original = gdn_type.forward_cuda
    source = textwrap.dedent(inspect.getsource(original))

    # 原版分别计算 QKVZ 和 BA。
    before = """    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)"""

    # 合并后只调用一次 linear，然后按最后一维切回原来的两个张量。
    after = """    packed = torch.nn.functional.linear(hidden_states, self.packed_weight)
    mixed_qkvz, ba = packed.split([16384, 96], dim=-1)
    mixed_qkvz = mixed_qkvz.contiguous()
    ba = ba.contiguous()"""

    if source.count(before) != 1:
        raise RuntimeError("Expected exactly one QKVZ and BA projection pair in forward_cuda")
    scope = dict(original.__globals__)
    exec(source.replace(before, after), scope)
    gdn_type.forward_cuda = scope["forward_cuda"]


@torch.inference_mode()
def pack_model_weights(model, gdn_type):
    """权重加载完毕后，每个 GDN 层只拼接一次。"""
    layers = [layer for layer in model.modules() if isinstance(layer, gdn_type)]
    if len(layers) != 48:
        raise ValueError(f"Expected 48 GDN layers, found {len(layers)}")

    for layer in layers:
        qkvz = layer.in_proj_qkvz
        ba = layer.in_proj_ba
        if not (
            layer.tp_size == 1
            and qkvz.bias is None and ba.bias is None
            and qkvz.weight.dtype == ba.weight.dtype == torch.bfloat16
            and qkvz.weight.shape == (16384, 5120)
            and ba.weight.shape == (96, 5120)
        ):
            raise ValueError("Expected TP1 BF16 QKVZ and BA weights without bias")

        # [16384, 5120] + [96, 5120] → [16480, 5120]
        packed = torch.cat([qkvz.weight, ba.weight], dim=0)
        layer.register_buffer("packed_weight", packed, persistent=False)

        # 两个原参数改用新矩阵的切片，共享底层存储。
        qkvz.weight.data, ba.weight.data = packed.split([16384, 96], dim=0)
    print("Packed 48 GDN projections", flush=True)


class GdnPackWorker(Worker):
    """独立 vLLM 入口。只在当前 Worker 进程生效。"""

    def init_device(self):
        result = super().init_device()
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )

        self.gdn_type = QwenGatedDeltaNetAttention
        install_packed_forward(self.gdn_type)
        return result

    @torch.inference_mode()
    def load_model(self, **kwargs):
        result = super().load_model(**kwargs)
        pack_model_weights(self.get_model(), self.gdn_type)
        return result
