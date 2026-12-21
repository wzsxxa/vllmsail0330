"""Keep a single read-only [0, 1] for the SAIL 0.33 packed PLA decode call."""
from functools import update_wrapper
from types import FunctionType

import torch
from window_worker import WindowWorker


class DecodeTorch:
    """Local namespace for one Python function only. Never modify torch.arange."""

    def __init__(self, device):
        self.offsets = torch.arange(2, dtype=torch.int32, device=device)

    def __getattr__(self, name):
        return getattr(torch, name)

    def arange(self, *args, **kwargs):
        if (len(args) == 1 and type(args[0]) is int and args[0] == 2
                and kwargs == {"device": self.offsets.device, "dtype": torch.int32}):
            return self.offsets
        return torch.arange(*args, **kwargs)


def install(device):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as consumer
    from vllm_sail.patch.enhancement.attention import gdn

    old = consumer.fused_recurrent_gated_delta_rule_packed_decode
    if (old is not gdn.fused_recurrent_gated_delta_rule_packed_decode
            or "get_sail_cuda_pla_k_last_packed" not in old.__code__.co_names
            or "arange" not in old.__code__.co_names):
        raise RuntimeError("Expected the vLLM-SAIL 0.33 packed PLA decode patch")
    proxy = DecodeTorch(device)
    # Allocate before graph capture; keep the tensor alive for the worker lifetime.
    torch.cuda.synchronize(device)
    new = FunctionType(old.__code__, dict(old.__globals__, torch=proxy),
                       old.__name__, old.__defaults__, old.__closure__)
    new.__kwdefaults__ = old.__kwdefaults__
    consumer.fused_recurrent_gated_delta_rule_packed_decode = update_wrapper(new, old)
    return proxy


class CachedWorker(WindowWorker):
    def init_device(self):
        result = super().init_device()
        self.decode_torch = install(self.device)
        return result
