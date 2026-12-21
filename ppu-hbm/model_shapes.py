"""Read vs GEMV for 305 random BF16 matrices with the original decode shapes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import torch
from bandwidth import CONFIGS
from device import check, elapsed, start, status
from partition import capture
from probe import SHAPES
from scan import make_read, validate


def layout():
    for i in range(64):
        if (i+1) % 4 == 0:
            yield "qkv"
        else:
            yield "gdn"
            yield "ba"
        yield from ("out", "gate_up", "down")
    yield "head"


def sweep(seed, direct):
    meta = start(seed)
    layers = list(layout())
    total = sum(SHAPES[k][0]*SHAPES[k][1]*2 for k in layers)
    assert total == 51_243_909_120 and len(layers) == 305
    if torch.cuda.mem_get_info()[0] < total + (5 << 30):
        raise RuntimeError("Insufficient free memory")
    spec = (32768, 8) if direct else CONFIGS["bf16"]
    read_mode = "load_only" if direct else "sum"
    if direct:
        from volatile_read import dispatch, instructions
    reads, gemvs, tests = [], [], {}
    xs = {k: torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
          for _, k in SHAPES.values()}
    for i, name in enumerate(layers):
        if i % 32 == 0:
            check()
        n, k = SHAPES[name]
        w = torch.randn((n,k), dtype=torch.bfloat16, device="cuda")
        if direct:
            def fn(weight=w):
                return dispatch(weight, *spec)
            out = None
        else:
            fn, out = make_read(w.view(-1), spec)
        reads.append(fn)
        y = torch.empty((1, n), dtype=w.dtype, device=w.device)
        gemvs.append(lambda x=xs[k], a=w.T, dst=y: torch.mm(x, a, out=dst))
        tests[name] = (w, out, xs[k], y)
    if direct:
        instructions(reads[0](), *spec)
    graphs = {read_mode: capture(reads), "gemv": capture(gemvs)}
    for graph in graphs.values():
        graph.replay()
    for w, out, x, y in tests.values():
        if not direct:
            validate(w.view(-1), out, spec)
        torch.testing.assert_close(y, torch.mm(x, w.T), rtol=0, atol=0)
    first = [read_mode, "gemv"] if seed%2 == 0 else ["gemv", read_mode]
    schedule = (first + first[::-1])*4
    rows = []
    for mode in schedule:
        check()
        fn = graphs[mode].replay
        elapsed(fn, 6)
        ms = [elapsed(fn, 3) for _ in range(5)]
        bw = total/1e6/median(ms)
        card = status()
        rows.append(dict(mode=mode, times_ms=ms, median_gb_s=bw, card=card))
        print(mode, round(median(ms),4), round(bw,2), card["clocks.cu"], card["power.draw"], flush=True)
    check()
    Path(f"results/model-{seed}.json").write_text(json.dumps(dict(
        meta=meta, shapes=SHAPES, counts=Counter(layers), weight_bytes=total,
        read_spec=spec, cases=rows), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    sweep(args.seed, args.direct)
