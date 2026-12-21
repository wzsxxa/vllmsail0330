"""Measure the effects of changing the launch size, keeping total payload fixed."""
import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
from bandwidth import CONFIGS, MIB
from device import check, elapsed, start, status
from scan import GIB, make_read, validate


def capture(fns):
    g = torch.cuda.CUDAGraph()
    for fn in fns:
        fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for fn in fns:
            fn()
    return g


def main(seed):
    meta = start(seed)
    data = torch.randn(4*GIB, device="cuda", dtype=torch.bfloat16)
    sizes = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    rng = random.Random(seed)
    rng.shuffle(sizes)
    trials = []
    for size in sizes:
        check()
        x = data.split(size*MIB//2)
        fns, outputs = zip(*(make_read(chunk, CONFIGS["bf16"]) for chunk in x))
        graph = capture(fns)
        elapsed(graph.replay, 32)
        times = [elapsed(graph.replay, 8) for _ in range(11)]
        for i in (0, len(x)//2, len(x)-1):
            validate(x[i], outputs[i], CONFIGS["bf16"])
        bw = data.nbytes / median(times) / 1e6
        print(size, len(x), round(bw, 2), flush=True)
        trials.append(dict(chunk_MiB=size, launches=len(x), times_ms=times,
                           median_gb_s=bw, card=status()))
        del graph, outputs, fns
    check()
    Path(f"results/partition-{seed}.json").write_text(json.dumps(dict(
        meta=meta, total_bytes=data.nbytes, config=CONFIGS["bf16"], cases=trials), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    main(parser.parse_args().seed)
