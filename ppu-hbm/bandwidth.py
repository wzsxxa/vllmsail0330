"""Held-out rotating read & D2D tests, with separate device-event intervals."""
import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
from device import check, elapsed, start, status
from scan import GIB, make_read, validate

MIB = 1 << 20
SIZES = (256, 1024, 4096, 8192)
# Each block reads exactly 8192 bytes and emits 4 bytes in all three cases.
CONFIGS = {"bf16": (2048, 8, 2, ""), "xor": (1024, 8, 2, ""), "fp32": (1024, 8, 2, "")}


def sample_sizes(data, target, mode, rng):
    sizes = list(SIZES)
    rng.shuffle(sizes)
    for size in sizes:
        nbytes = size*MIB
        lanes = min(8, data.nbytes // nbytes)
        assert lanes >= 2
        chunks = data[:lanes*nbytes//data.element_size()].chunk(lanes)
        reads = []
        if mode == "copy":
            for chunk in chunks:
                reads.append(lambda x=chunk: target[:x.numel()].copy_(x))
            traffic = nbytes*2
        else:
            for chunk in chunks:
                fn, out = make_read(chunk, CONFIGS[mode])
                fn()
                validate(chunk, out, CONFIGS[mode])
                reads.append(fn)
            traffic = nbytes

        def cycle():
            for fn in reads:
                fn()

        # Warm up before each case. One timing interval moves >=64 GiB.
        check()
        count = max(1, 64*GIB//(lanes*traffic))
        elapsed(cycle, count*4)
        samples = [elapsed(cycle, count)/lanes for _ in range(11)]
        check()
        if mode == "copy":
            assert torch.equal(target[:chunks[-1].numel()], chunks[-1])
        row = dict(mode=mode, input_MiB=size, lanes=lanes, calls_per_interval=lanes*count,
                   times_ms=samples, median_gb_s=traffic/1e6/median(samples), card=status())
        print(mode, size, round(row["median_gb_s"], 2), flush=True)
        yield row


def main(seed):
    rng = random.Random(seed)
    meta = start(seed)
    modes = ["bf16", "fp32", "xor", "copy"]
    rng.shuffle(modes)
    data = torch.randn(8*GIB, device="cuda", dtype=torch.bfloat16)
    fp32 = torch.randn(4*GIB, device="cuda", dtype=torch.float32)
    target = torch.empty(4*GIB, device="cuda", dtype=torch.bfloat16)
    inputs = {"bf16": data, "xor": data.view(torch.int32), "fp32": fp32, "copy": data}
    cases = []
    for mode in modes:
        cases.extend(sample_sizes(inputs[mode], target, mode, rng))
    check()
    Path(f"results/rotating-{seed}.json").write_text(json.dumps(dict(
        meta=meta, configs=CONFIGS, cases=cases), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    main(parser.parse_args().seed)
