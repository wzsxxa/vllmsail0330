"""Tune vLLM's stock Triton unified attention only for the one-query path."""
from types import FunctionType


class Launch:
    def __init__(self, kernel, **kwargs):
        self.kernel = kernel
        self.kwargs = kwargs

    def __getitem__(self, grid):
        launch = self.kernel[grid]
        def wrapped(**kwargs):
            return launch(**dict(kwargs, **self.kwargs))
        return wrapped


def tune(original, tile, warps, reduction):
    g = original.__globals__.copy()
    select = g["_get_tile_size"]
    def choose(*args, is_prefill):
        if is_prefill:
            return select(*args, is_prefill=True)
        return tile
    g.update(_get_tile_size=choose,
             kernel_unified_attention=Launch(g["kernel_unified_attention"], num_warps=warps),
             reduce_segments=Launch(g["reduce_segments"], num_warps=reduction))
    tuned = FunctionType(original.__code__, g, original.__name__,
                         original.__defaults__, original.__closure__)
    tuned.__kwdefaults__ = original.__kwdefaults__
    return tuned


def install(segments, tile, warps, reduction):
    from vllm.v1.attention.backends import triton_attn as mod
    original = mod.unified_attention
    tuned = tune(original, tile, warps, reduction)
    if mod.NUM_PAR_SOFTMAX_SEGMENTS != 16:
        raise RuntimeError("Unexpected vLLM version")
    mod.NUM_PAR_SOFTMAX_SEGMENTS = segments
    def dispatch(*args, **kwargs):
        if (not args and kwargs.get("max_seqlen_q") == 1
                and kwargs["q"].shape == (1,24,256)):
            if kwargs.get("num_par_softmax_segments") != segments:
                raise RuntimeError("Wrong segment count")
            return tuned(**kwargs)
        return original(*args, **kwargs)
    mod.unified_attention = dispatch
