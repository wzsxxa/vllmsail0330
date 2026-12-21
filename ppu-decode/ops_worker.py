"""Process-local experiment for TP1 BF16 Qwen3.8-27B, static weights only."""
import os

import torch
from gdn_pack.worker import install_packed_forward as pack, pack_model_weights
from window_worker import WindowWorker


class OpsWorker(WindowWorker):
    def init_device(self):
        result = super().init_device()
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
        self.gdn_type = QwenGatedDeltaNetAttention
        self.mode = os.environ["TEST_OP"]
        if self.mode == "pack":
            pack(self.gdn_type)
        if self.mode == "out":
            install_out()
        if self.mode not in ("pack", "out"):
            raise ValueError(self.mode)
        return result

    @torch.inference_mode()
    def load_model(self, **kwargs):
        result = super().load_model(**kwargs)
        if self.mode == "pack":
            pack_model_weights(self.get_model(), self.gdn_type)
        return result


def install_out():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from gemv import launch

    original = UnquantizedLinearMethod.apply

    @torch.library.custom_op("decode_test::out_proj", mutates_args=())
    def project(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if x.shape != (1,6144) or not x.is_contiguous() or not w.is_contiguous():
            return torch.nn.functional.linear(x, w)
        y = x.new_empty((1,5120))
        launch(x, w, y, (1,1024,8))
        return y

    @project.register_fake
    def fake(x, w):
        return x.new_empty((*x.shape[:-1], w.shape[0]))

    def apply(self, layer, x, bias=None):
        if (bias is None and layer.weight.shape == (5120,6144)
                and layer.weight.dtype == x.dtype == torch.bfloat16):
            return project(x, layer.weight)
        return original(self, layer, x, bias)

    UnquantizedLinearMethod.apply = apply
