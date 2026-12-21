"""One-token BF16 depthwise Conv1d + GDN output initialization for Qwen3.8-27B."""
import torch
import triton
import triton.language as tl


@triton.jit
def _conv_clear(X, State, Weight, Idx, Core, CACHE: tl.constexpr,
                FEAT: tl.constexpr, TIME: tl.constexpr, BLOCK: tl.constexpr):
    # Preserve the zero buffer even for the vLLM null cache slot.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Core + i, 0., mask=i < 6144)
    slot = tl.load(Idx).to(tl.int64)
    if slot <= 0:
        return
    s = State + slot * CACHE + i * FEAT
    a = tl.load(s)
    b = tl.load(s + TIME)
    c = tl.load(s + TIME * 2)
    x = tl.load(X + i)
    acc = tl.full((BLOCK,), 0., tl.float32)
    acc += a * tl.load(Weight + i*4)
    acc += b * tl.load(Weight + i*4 + 1)
    acc += c * tl.load(Weight + i*4 + 2)
    acc += x * tl.load(Weight + i*4 + 3)
    tl.store(s, b)
    tl.store(s + TIME, c)
    tl.store(s + TIME * 2, x)
    tl.store(X + i, acc / (1 + tl.exp(-acc)))


def conv_clear(x, state, w, idx, core, block=256, warps=4):
    assert x.shape == (1,10240) and x.stride(-1) == 1
    assert state.shape[1:] == (10240,3) and idx.shape == (1,)
    assert w.shape == (10240,4) and w.is_contiguous()
    assert core.shape == (1,48,128) and core.is_contiguous()
    assert x.dtype == w.dtype == state.dtype == core.dtype == torch.bfloat16
    assert 10240 % block == 0
    _conv_clear[(10240//block,)](x, state, w, idx, core, *state.stride(),
                                 block, num_warps=warps)
