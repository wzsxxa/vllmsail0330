"""Compare the actual dispatch against BF16 linear using random weights and rows."""
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent.parent / "round3")]
from memory import timing
from gemv_adapter.kernels import launch
from gemv_adapter.shapes import PROJECTIONS


SEED = 20261221
COPIES = 8
ROWS = (1, 2, 3, 4, 8, 16, 17, 32, 65, 127)


def error(reference, actual):
    base = reference.double()
    delta = actual.double() - base
    assert torch.isfinite(delta).all()
    return dict(elements=base.numel(), different=int((delta != 0).sum()),
                max_abs=float(delta.abs().max()), rel_l2=float(delta.norm()/base.norm()))


def test(n, k):
    weights = torch.randn((COPIES, n, k), dtype=torch.bfloat16, device="cuda")
    sample = torch.linspace(0, n - 1, 32).round().long()
    samples = [w.index_select(0, sample.to(w.device)).cpu().double() for w in weights.unbind()]
    results = {}
    for m in ROWS:
        # More repeats for small inputs. All matmuls keep their real row count.
        repeats = max(1, 16 // m)
        inputs = weights.new_empty((COPIES, repeats, m, k)).normal_()
        ref = weights.new_empty((COPIES, repeats, m, n))
        out = torch.empty_like(ref)
        gold = []
        for i, w in enumerate(weights.unbind()):
            for j in range(repeats):
                x = inputs[i, j]
                ref[i, j].copy_(torch.nn.functional.linear(x, w))
                launch(x, w, out[i, j])
            gold.append(inputs[i].cpu().double() @ samples[i].T)
        gold = torch.stack(gold)
        a, b = ref.cpu(), out.cpu()
        row = dict(repeats=repeats, native_vs_hand=error(a, b),
                   fp64_vs_native=error(gold, a[..., sample]),
                   fp64_vs_hand=error(gold, b[..., sample]))
        assert row["native_vs_hand"]["rel_l2"] < .002, (n, k, m, row)
        results[m] = row

        # The performance benchmark uses only one request and one token.
        if m == 1:
            def cycle(hand):
                for i, w in enumerate(weights.unbind()):
                    x, y = inputs[i, 0], out[i, 0]
                    if hand:
                        launch(x, w, y)
                    else:
                        torch.mm(x, w.T, out=y)

            measurements = dict(native=[], hand=[])
            for key in ("native", "hand", "hand", "native"):
                times = timing(lambda: cycle(key == "hand"), repeats=7, loops=6)
                measurements[key].extend(t / COPIES for t in times)
            row["samples_us"] = measurements
            row["median_us"] = {key: median(v) for key, v in measurements.items()}
        print(n, k, m, row["native_vs_hand"], row.get("median_us", ""), flush=True)
    return results


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.cuda.set_stream(torch.cuda.Stream())
    data = dict(device=os.environ["CUDA_VISIBLE_DEVICES"], seed=SEED, dtype="bfloat16",
                weights=COPIES, rows=ROWS, results={})
    dest = ROOT / ".local"
    dest.mkdir(exist_ok=True)
    for key, (n, k, _, _) in PROJECTIONS.items():
        data["results"][key] = test(n, k)
        (dest / "micro.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
