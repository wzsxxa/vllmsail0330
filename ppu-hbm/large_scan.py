"""Retune for a large, non-repeated address range, independent of scan.py's winner."""
import json
from pathlib import Path
import random
from statistics import median

import torch
from device import start, check, status, elapsed
from scan import GIB, make_read, validate
from partition import capture


def main():
    meta = start(7864)
    modes = ("bf16", "xor")
    rng = random.Random(meta["seed"])
    base = torch.randn(8*GIB, dtype=torch.bfloat16, device="cuda")
    configs = [(mode, (b, w, c, "")) for mode in modes for w in (1,2,4,8,16)
               for b in (256,512,1024,2048,4096,8192) for c in (1,2,4,8)
               if 4 <= b//(w*32) <= 32 and 8 <= b*c//(w*32) <= 64]
    rng.shuffle(configs)
    graphs, holds, rows = {}, [], []
    for i,(mode, spec) in enumerate(configs,1):
        if i%4 == 0:
            check()
        x = base if mode == 'bf16' else base.view(torch.int32)
        # Two launches, each 8 GiB, avoid benchmarking a small hot buffer.
        chunks = x.chunk(2)
        fns, ys = zip(*(make_read(chunk, spec) for chunk in chunks))
        for fn, chunk, y in zip(fns, chunks, ys):
            fn()
            validate(chunk, y, spec)
        graphs[mode,spec] = capture(fns)
        holds.append(ys)
        if i%12==0:
            print("compiled", i, len(configs), flush=True)
    for order in (configs, list(reversed(configs))):
        for mode, spec in order:
            check()
            fn = graphs[mode, spec].replay
            elapsed(fn, 2)
            ms = [elapsed(fn, 2) for _ in range(5)]
            row = dict(mode=mode, spec=spec, times_ms=ms, median_gb_s=base.nbytes/median(ms)/1e6,
                       card=status())
            print(mode, spec[:3], round(row["median_gb_s"],2), row["card"]["clocks.cu"], flush=True)
            rows.append(row)
    check()
    Path("results/large-scan.json").write_text(json.dumps(dict(meta=meta, total_bytes=base.nbytes,
                cases=rows), indent=2)+"\n")


if __name__ == "__main__":
    main()
