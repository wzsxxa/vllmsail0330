"""Independent confirmation, with events on a continuously queued execution stream."""
import json
from pathlib import Path
import time

import torch
from device import check, start, status
from partition import capture
from scan import GIB
from volatile_read import dispatch, instructions


def main():
    meta = start(65814)
    block, warps = 131072, 16
    inputs = torch.randn(24*GIB, device="cuda", dtype=torch.bfloat16)
    chunks = inputs.chunk(6)
    info = instructions(dispatch(chunks[0], block, warps), block, warps)
    graph = capture([lambda x=v: dispatch(x, block, warps) for v in chunks])
    for _ in range(16):
        graph.replay()
    torch.cuda.synchronize()
    check()
    samples, per_sample = 64, 24
    events = [torch.cuda.Event(enable_timing=True) for _ in range(samples+1)]
    snapshots = []
    t0 = time.perf_counter()
    events[0].record()
    for i in range(1, samples+1):
        for _ in range(per_sample):
            graph.replay()
        events[i].record()
        if i > 1:
            # The following interval is already enqueued while the CPU polls.
            events[i-1].synchronize()
            check()
            snapshots.append(status())
    events[-1].synchronize()
    wall = time.perf_counter() - t0
    check()
    times = [e.elapsed_time(f) for e, f in zip(events, events[1:])]
    ms = events[0].elapsed_time(events[-1])
    payload = inputs.nbytes*per_sample*samples
    result = dict(meta=meta, block=block, warps=warps, disasm=info, bytes_per_graph=inputs.nbytes,
                  graphs_per_interval=per_sample, interval_ms=times, total_ms=ms,
                  wall_s=wall, snapshots=snapshots, gb_s=payload/ms/1e6)
    Path("results/sustained.json").write_text(json.dumps(result, indent=2)+"\n")
    print("elapsed s", round(ms/1e3,3), "wall s", round(wall,3),
          "device GB/s", round(result["gb_s"],2), "wall GB/s", round(payload/wall/1e9,2))


if __name__ == "__main__":
    main()
