"""BF16 one-token GDN projections on a single PPU, with independent weights."""
import json
import os
from pathlib import Path

import torch
from torch.nn.functional import linear


@torch.inference_mode()
def measure():
    torch.manual_seed(4242)
    stats = {key: dict(elements=0, different=0, max_abs=0.0, nonfinite_pairs=0, examples=[])
             for key in ("qkvz", "ba")}

    def rand(rows):
        return torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16)

    for w in range(8):
        weights = rand(16384), rand(96)
        packed = torch.cat(weights)
        for i in range(16):
            x = rand(1)
            refs = [linear(x, w) for w in weights]
            splits = linear(x, packed).split([16384, 96], dim=-1)
            for row, ref, actual, weight in zip(stats.values(), refs, splits, weights, strict=True):
                diff = ref.float() - actual.contiguous().float()
                if (diff != 0).any() and len(row["examples"]) < 4:
                    j = int((diff[0] != 0).nonzero()[0].item())
                    fp64 = x[0].cpu().double().dot(weight[j].cpu().double()).item()
                    row["examples"].append(dict(weight=w, input=i, column=j,
                                                original=ref[0, j].item(),
                                                packed=actual[0, j].item(), cpu_fp64=fp64))
                row["elements"] += ref.numel()
                row["different"] += (ref != actual).sum().item()
                row["nonfinite_pairs"] += (~torch.isfinite(diff)).sum().item()
                row["max_abs"] = max(row["max_abs"], diff.abs().max().item())
    return dict(seed=4242, device=os.environ["CUDA_VISIBLE_DEVICES"],
                dtype="bfloat16", weights=8, inputs_per_weight=16, **stats)


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / ".local" / "micro-result.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(measure(), indent=2) + "\n")
    print(output.read_text())
