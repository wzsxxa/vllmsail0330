"""Process-local experiment for TP1 BF16 Qwen3.8-27B, static weights only."""
import inspect
import os
import textwrap

import torch
from window_worker import WindowWorker


def pack(cls):
    old = cls.forward_cuda
    code = textwrap.dedent(inspect.getsource(old))
    pattern = """    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)"""
    if code.count(pattern) != 1:
        raise RuntimeError("Unexpected GDN implementation")
    replacement = """    packed = torch.nn.functional.linear(hidden_states, self.packed_weight)
    mixed_qkvz, ba = packed.split([16384, 96], dim=-1)
    mixed_qkvz = mixed_qkvz.contiguous()
    ba = ba.contiguous()"""
    scope = dict(old.__globals__)
    exec(code.replace(pattern, replacement), scope)
    cls.forward_cuda = scope["forward_cuda"]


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
            layers = [m for m in self.get_model().modules() if isinstance(m, self.gdn_type)]
            assert len(layers) == 48, len(layers)
            for m in layers:
                q, b = m.in_proj_qkvz, m.in_proj_ba
                assert q.bias is b.bias is None and m.tp_size == 1
                assert q.weight.dtype == b.weight.dtype == torch.bfloat16
                assert q.weight.shape == (16384,5120) and b.weight.shape == (96,5120)
                w = torch.cat([q.weight, b.weight])
                m.register_buffer("packed_weight", w, persistent=False)
                q.weight.data, b.weight.data = w.split([16384,96])
            print("Packed 48 GDN projections", flush=True)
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
