"""Candidate screening on 1 GiB of random data. Use a separate run for confirmation."""
import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np
import torch
from device import start, check, elapsed, status
from kernels import stream_read

GIB = 1 << 30


def make_read(data, spec):
    block, warps, chunks, cache = spec
    xor = data.dtype == torch.int32
    n = data.numel()
    assert data.is_contiguous() and n % (block * chunks) == 0
    count = n // (block * chunks)
    out = torch.empty(count, dtype=torch.int32 if xor else torch.float32, device=data.device)

    def run():
        stream_read[(count,)](data, out, block, chunks, xor, cache, num_warps=warps)

    return run, out


def validate(data, out, spec):
    block, _, chunks, _ = spec
    step = block * chunks
    n = out.numel()
    ids = [0, 1, n//4-1, n//4, n//2-1, n//2, n//2+1, n-2, n-1]
    ids += random.Random(2718).sample(range(n), min(n, 23))
    ids = torch.tensor(ids, device=data.device)
    selected = data.view(n, step).index_select(0, ids)
    actual = out.index_select(0, ids).cpu().numpy()
    if data.dtype == torch.int32:
        expected = np.bitwise_xor.reduce(selected.cpu().numpy(), axis=1)
        np.testing.assert_array_equal(actual, expected)
    else:
        expected = selected.float().cpu().numpy().sum(axis=1, dtype=np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)


def scan(mode, path, seed):
    meta = start(seed)
    data = torch.randn(GIB // (4 if mode == "fp32" else 2),
                       device="cuda", dtype=torch.float32 if mode == "fp32" else torch.bfloat16)
    if mode == "xor":
        data = data.view(torch.int32)
    configs = [(b, w, c, "") for w in (1, 2, 4, 8)
               for b in (256, 512, 1024, 2048, 4096, 8192) for c in (1, 2, 4)
               if 4 <= b // (32*w) <= 32 and b*c // (32*w) <= 64]
    random.Random(seed).shuffle(configs)
    warm, _ = make_read(data, [1024, 4, 1, ""])
    elapsed(warm, 500)
    rows = []
    print("start", mode, len(configs), flush=True)
    for spec in configs:
        check()
        fn, out = make_read(data, spec)
        fn()
        validate(data, out, spec)
        elapsed(fn, 4)
        ms = [elapsed(fn, 16) for _ in range(5)]
        row = dict(spec=spec, ms=ms, gb_s=GIB/1e6/statistics.median(ms))
        rows.append(row)
        print(mode, spec, round(row["gb_s"], 2), flush=True)
    check()
    path.write_text(json.dumps(dict(mode=mode, nbytes=GIB, meta=meta, end=status(),
                                    samples=rows), indent=2)+"\n")
    print("best", mode, max(rows, key=lambda row: row["gb_s"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bf16", "xor", "fp32"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    scan(args.mode, Path(f"results/scan-{args.mode}.json"), args.seed)
