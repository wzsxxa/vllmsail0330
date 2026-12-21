"""Standalone inputs for acu. Keep profiling separate from the timing passes."""
import argparse
import torch
from bandwidth import CONFIGS, MIB
from device import check, start
from scan import make_read, validate

SHAPES = {
    "gate_up": (34816, 5120), "down": (5120, 17408), "gdn": (16384, 5120),
    "ba": (96, 5120), "qkv": (14336, 5120), "out": (5120, 6144), "head": (248320, 5120),
}


def one_case(mode, size, seed=710):
    start(seed)
    if mode in SHAPES:
        n, k = SHAPES[mode]
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        x = torch.randn((1, k), device="cuda", dtype=w.dtype)
        y = torch.empty((1, n), device="cuda", dtype=w.dtype)
        def fn():
            torch.mm(x, w.T, out=y)
    else:
        w = torch.randn(size*MIB//2, device="cuda", dtype=torch.bfloat16)
        if mode == "xor":
            w = w.view(torch.int32)
        fn, y = make_read(w, CONFIGS[mode])
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    check()
    if mode not in SHAPES:
        validate(w, y, CONFIGS[mode])
    print("payload bytes", w.nbytes, "result bytes", y.nbytes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bf16", "xor", *SHAPES])
    parser.add_argument("size", type=int, nargs="?", default=1024)
    args = parser.parse_args()
    one_case(args.mode, args.size)
