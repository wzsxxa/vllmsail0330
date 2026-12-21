"""Read every element, emit one FP32 sum or one int32 checksum per program."""
import triton
import triton.language as tl


@triton.jit
def stream_read(x, y, BLOCK: tl.constexpr, CHUNKS: tl.constexpr,
                XOR: tl.constexpr, CACHE: tl.constexpr):
    # Upcast the base *before* multiplication, including for > 4 GiB of BF16.
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * (BLOCK * CHUNKS) + tl.arange(0, BLOCK)
    if XOR:
        words = tl.load(x + idx, cache_modifier=CACHE)
        for j in tl.static_range(1, CHUNKS):
            words ^= tl.load(x + (idx + BLOCK * j), cache_modifier=CACHE)
        result = tl.xor_sum(words, axis=0)
    else:
        acc = tl.load(x + idx, cache_modifier=CACHE).to(tl.float32)
        for j in tl.static_range(1, CHUNKS):
            acc += tl.load(x + (idx + BLOCK * j), cache_modifier=CACHE).to(tl.float32)
        result = tl.sum(acc, axis=0)
    tl.store(y + pid, result)
