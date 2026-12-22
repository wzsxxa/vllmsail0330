"""Use one-token calls for both BF16 accuracy and graph-replay timings."""
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
from gemv_adapter.shapes import PROJECTIONS

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "round3"))
from swizzle import candidate
from memory import timing

SEED = 20261221
WEIGHTS, INPUTS = 8, 16


def error(reference, actual):
    base = reference.double()
    delta = actual.double() - base
    assert torch.isfinite(delta).all()
    return dict(elements=base.numel(), different=int((delta != 0).sum()),
                max_abs=float(delta.abs().max()), rel_l2=float(delta.norm()/base.norm()))


def test(n, k, groups, calls):
    assert k % 1024 == 0 and n % groups == 0
    spec = ("mv", 1024, 8, groups)
    w = torch.randn((WEIGHTS, n, k), device="cuda", dtype=torch.bfloat16)
    x = torch.randn((WEIGHTS, INPUTS, k), device="cuda", dtype=w.dtype)
    native = x.new_empty((WEIGHTS, INPUTS, n))
    striped, sequential = torch.empty_like(native), torch.empty_like(native)
    # Full-output comparison and an independent FP64 check of 32 rows per weight.
    sample = torch.linspace(0, n-1, 32).round().long()
    reference = []
    for i, matrix in enumerate(w.unbind()):
        for j in range(INPUTS):
            data = x[i, j:j+1]
            native[i, j:j+1] = torch.nn.functional.linear(data, matrix)
            candidate(data, matrix, striped[i, j:j+1], spec)
            candidate(data, matrix, sequential[i, j:j+1], ("mv", 1024, 8, 0))
        selected = matrix.index_select(0, sample.to(w.device)).cpu().double()
        reference.append(x[i].cpu().double() @ selected.T)
    reference = torch.stack(reference)
    a, b, c = native.cpu(), striped.cpu(), sequential.cpu()
    quality = dict(native_vs_hand=error(a, b), sequential_vs_hand=error(c, b),
                   fp64_vs_native=error(reference, a[:, :, sample]),
                   fp64_vs_hand=error(reference, b[:, :, sample]))

    # The same inputs, output buffers and eight weight matrices for each mode.
    # Forward and reverse order bracket the permutation control.
    buf = torch.empty_like(native[:, 0, :], memory_format=torch.contiguous_format)
    def cycle(mode):
        for i, matrix in enumerate(w.unbind()):
            data, out = x[i, :1], buf[i:i+1]
            if mode == "native":
                torch.mm(data, matrix.T, out=out)
            else:
                candidate(data, matrix, out, spec if mode == "hand" else ("mv", 1024, 8, 0))

    times = {key: [] for key in ("native", "sequential", "hand")}
    for key in (*times, *reversed(times)):
        samples = timing(lambda: cycle(key), repeats=7, loops=6)
        times[key].extend(v / WEIGHTS for v in samples)
    return dict(shape=[n, k], groups=groups, calls_per_step=calls, quality=quality,
                samples_us=times, median_us={k: median(v) for k,v in times.items()})


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.cuda.set_stream(torch.cuda.Stream())
    results = {}
    for name, spec in PROJECTIONS.items():
        row = results[name] = test(*spec)
        print(name, row["median_us"], row["quality"]["native_vs_hand"], flush=True)
    data = dict(device=os.environ["CUDA_VISIBLE_DEVICES"], seed=SEED, dtype="bfloat16",
                weights=WEIGHTS, inputs_per_weight=INPUTS, results=results)
    dest = ROOT / ".local"
    dest.mkdir(exist_ok=True)
    (dest / "micro.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
