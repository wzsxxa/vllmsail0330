"""Confirm the large-scan winners with new data. Observe clocks without changing them."""
import argparse
import json
import threading
import time
from statistics import median
from pathlib import Path

import torch
from device import check, elapsed, start, status
from scan import GIB, make_read, validate
from partition import capture

CONFIGS = {"bf16": (1024,4,2,""), "xor": (8192,16,4,""), "repeat": (2048,8,2,"")}
INTERVALS = 14
CALLS = 64


def main(seed, wide):
    meta = start(seed)
    x = torch.randn((24 if wide else 8)*GIB, dtype=torch.bfloat16, device="cuda")
    if wide:
        # Compare equal logical writes per byte for the 8 KiB variants.
        modes = ["sum8", "xor8", "xor", "bf16"]
        configs = {k: CONFIGS[k] for k in ("bf16", "xor")}
        configs.update(sum8=(2048, 8, 2, ""), xor8=(1024, 8, 2, ""))
    else:
        y = torch.empty(4*GIB, dtype=torch.bfloat16, device="cuda")
        a, b = x.chunk(2)
        modes = ["repeat", "bf16", "xor", "copy"]
        configs = CONFIGS
    if seed % 2 == 1:
        modes.reverse()
    cases = []
    for mode in modes:
        check()
        if mode == "copy":
            graph = capture([lambda: y.copy_(a), lambda: y.copy_(b)])
            traffic = 32*GIB
            output = 16*GIB
        else:
            data = x.view(torch.int32) if mode.startswith("xor") else x
            chunks = data.chunk(6 if wide else 2) if mode != "repeat" else [data[:GIB//2]]*16
            fns, outs = zip(*(make_read(chunk, configs[mode]) for chunk in chunks))
            graph = capture(fns)
            traffic = x.nbytes
            output = sum(t.nbytes for t in outs)
        calls = 24 if wide else (CALLS if mode != "copy" else CALLS//2)
        elapsed(graph.replay, 8)
        if mode == "copy":
            assert torch.equal(y, b)
        else:
            for chunk, out in zip(chunks, outs):
                validate(chunk, out, configs[mode])
        monitor, errors = [], []
        stop = threading.Event()
        t0 = time.perf_counter()
        def observe():
            while not stop.is_set():
                try:
                    check()
                    monitor.append(dict(seconds=time.perf_counter()-t0, card=status()))
                except Exception as exc:
                    errors.append(exc)
                    return
                stop.wait(0.25)

        thread = threading.Thread(target=observe, daemon=True)
        thread.start()
        times = []
        try:
            for _ in range(INTERVALS):
                if errors:
                    raise errors[0]
                times.append(elapsed(graph.replay, calls))
        finally:
            stop.set()
            thread.join()
        duration = time.perf_counter() - t0
        check()
        if errors:
            raise errors[0]
        if len(monitor) < 10:
            raise RuntimeError("Insufficient monitoring data")
        bw = traffic/1e6/median(times[4:])
        print(mode, "GB/s", round(bw,2), "duration", round(duration,2),
              "first", round(traffic/1e6/times[0],2), flush=True)
        cases.append(dict(mode=mode, traffic_bytes=traffic, output_bytes=output, times_ms=times,
                          graphs_per_interval=calls,
                          wall_seconds=duration, snapshots=monitor, steady_gb_s=bw))
        del graph
    label = "wide" if wide else "steady"
    Path(f"results/{label}-{seed}.json").write_text(json.dumps(
        dict(meta=meta, cases=cases, configs=configs), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    main(args.seed, args.wide)
