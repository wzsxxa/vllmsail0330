"""Rotate a fixed-size 1 GiB launch over progressively larger address ranges."""
import json
from pathlib import Path
from statistics import median

import torch
from device import check, elapsed, start, status
from bandwidth import CONFIGS
from scan import GIB, make_read, validate
from partition import capture


def main():
    meta = start(2934)
    x = torch.randn(8*GIB, device="cuda", dtype=torch.bfloat16)
    chunks = x.chunk(16)
    config = CONFIGS["bf16"]
    fns, outs = zip(*(make_read(chunk, config) for chunk in chunks))
    # Replay exactly 16 kernels with independent output regions. Only input rotation changes.
    graphs = {}
    for span in (1,2,3,4,8,16):
        seq = [make_reader(chunks[i % span], outs[i], config) for i in range(16)]
        graphs[span] = capture(seq)
        graphs[span].replay()
        for i in (0, 7, 15):
            validate(chunks[i % span], outs[i], config)
    records = []
    for span in (1,2,3,4,8,16,16,8,4,3,2,1):
        check()
        replay = graphs[span].replay
        elapsed(replay, 16)
        times = [elapsed(replay, 4) for _ in range(9)]
        bw = 16*GIB / median(times) / 1e6
        card = status()
        print(span, round(bw, 2), card["clocks.cu"], card["power.draw"], flush=True)
        records.append(dict(unique_GiB=span, times_ms=times, median_gb_s=bw, card=card))
    check()
    Path("results/footprint.json").write_text(json.dumps(dict(
        meta=meta, config=config, bytes_per_graph=16*GIB, cases=records), indent=2)+"\n")


def make_reader(x, y, spec):
    from kernels import stream_read
    def run():
        stream_read[(y.numel(),)](x, y, spec[0], spec[2], False, spec[3], num_warps=spec[1])
    return run


if __name__ == "__main__":
    main()
