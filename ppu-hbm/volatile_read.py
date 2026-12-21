"""No-store read test. Verify that all expected vector loads survived compilation."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

import torch
import triton
import triton.language as tl
from device import start, elapsed, check, status
from scan import GIB
from partition import capture


@triton.jit
def load_only(x, BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.load(x + offset, volatile=True)


def dispatch(x, block, warps):
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.numel() % block == 0
    return load_only[(x.numel()//block,)](x, block, num_warps=warps)


def instructions(k, block, warps):
    tool = os.getenv("HGOBJDUMP", "/usr/local/PPU_SDK/bin/hgobjdump")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"read.hgbin"
        path.write_bytes(k.asm["hgbin"])
        isa = subprocess.check_output([tool, "--dump-isa", str(path)], text=True)
    disassembly = isa.split("<load_only>:",1)[1].split("<BB",1)[0].strip()
    loads = disassembly.count("vmem.ld.")
    width = triton.runtime.driver.active.get_current_target().warp_size
    assert "isVolatile = true" in k.asm["ttir"]
    assert "ppu.ld.volatile.global" in k.asm["llir"]
    assert loads == disassembly.count("vmem.ld.b32x4.")
    assert loads * 16 * width * warps == block * 2
    assert not re.search(r"\b(?:s|v)mem\.(?:st|atom)", disassembly)
    return dict(warp_size=width, loads_16B_per_lane=loads, isa=disassembly)


def main(seed, extended=False, deep=False):
    meta = start(seed)
    x = torch.randn(24*GIB, device="cuda", dtype=torch.bfloat16)
    views = x.chunk(6)
    configs = [(4096,8), (2048,4), (8192,16), (4096,4), (8192,8)]
    if extended:
        configs = [(8192,8), (16384,16), (8192,4), (16384,8), (32768,16),
                   (16384,4), (32768,8), (65536,16)]
    if deep:
        configs = [(32768,8), (16384,2), (32768,4), (65536,8), (131072,16),
                   (32768,2), (65536,4), (131072,8)]
    if seed % 2:
        configs.reverse()
    cases = []
    for block, warps in configs:
        check()
        info = instructions(dispatch(views[0], block, warps), block, warps)
        graph = capture([lambda chunk=v: dispatch(chunk, block, warps) for v in views])
        elapsed(graph.replay, 8)
        times, cards = [], []
        for _ in range(14):
            times.append(elapsed(graph.replay, 24))
            check()
            cards.append(status())
        bw = x.nbytes/1e6/median(times[4:])
        cases.append(dict(block=block, warps=warps, disasm=info, times_ms=times,
                          steady_gb_s=bw, snapshots=cards))
        print(block, warps, round(bw,2), info["loads_16B_per_lane"], flush=True)
        del graph
    check()
    label = "deep" if deep else ("extended" if extended else "direct")
    Path(f"results/{label}-{seed}.json").write_text(json.dumps(dict(
        meta=meta, bytes_per_graph=x.nbytes, graphs_per_interval=24, cases=cases), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extended", action="store_true")
    mode.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    main(args.seed, args.extended, args.deep)
