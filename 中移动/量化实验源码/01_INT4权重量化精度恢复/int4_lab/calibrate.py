"""从独立 BF16 采集得到的输入拟合 D、H，并记录逐投影的三种 G32 误差。"""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import aware4, lowbit, refit4


def parts(layer):
    # 合并方式与 vLLM 加载后的物理投影一致。
    result = {
        "mlp.gate_up_proj": ["mlp.gate_proj", "mlp.up_proj"],
        "mlp.down_proj": ["mlp.down_proj"],
    }
    if layer % 4 == 3:
        result.update(
            {
                "self_attn.qkv_proj": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                "self_attn.o_proj": ["self_attn.o_proj"],
            }
        )
    else:
        result.update(
            {
                "linear_attn.in_proj_qkvz": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"],
                "linear_attn.out_proj": ["linear_attn.out_proj"],
            }
        )
    return result


def weight(model, index, layer, names):
    pieces = []
    for name in names:
        key = f"model.language_model.layers.{layer}.{name}.weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as f:
            pieces.append(f.get_tensor(key).cuda())
    return torch.cat(pieces)


def estimate(layer, name, w, samples, candidates, errors):
    # 前 4 条序列 × 32 行用于校准，其余 128 行只用于独立误差对照。
    x = torch.cat([v["test"] for v in samples]).cuda().float()
    train, holdout = x[:128], x[128:]
    reference = x @ w.float().T

    def rel(actual, expected):
        return ((actual - expected).norm() / expected.norm()).item()

    def restore(weights, group_size):
        return lowbit.decoded(*lowbit.encode(weights, group_size)).float()

    rows = []
    for alpha in (0.0, 0.25, 0.5, 0.75):
        d, _ = aware4.channel_stats(train, alpha)
        quant = restore(w.float() * d, 64)
        output = (x * d.reciprocal()).bfloat16().float() @ quant.T
        row = {
            "i": layer,
            "name": name,
            "alpha": alpha,
            "fit": rel(output[:128], reference[:128]),
            "eval": rel(output[128:], reference[128:]),
        }
        rows.append(row)
        print(json.dumps(row), file=candidates)
        del quant

    # 按 G64 校准误差选定指数，在后面的 G32 试验中固定此选择。
    alpha = aware4.choose(rows)[layer, name]
    d, h = aware4.channel_stats(train, alpha)
    rescaled = (holdout * d.reciprocal()).bfloat16().float()
    target = reference[128:]
    raw = rel(holdout @ restore(w, 32).T, target)
    before = rel(rescaled @ restore(w.float() * d, 32).T, target)
    code, scales = refit4.calibrated(w, d, h)
    after = rel(rescaled @ lowbit.decoded(code, scales).float().T, target)
    print(
        json.dumps(
            {"i": layer, "name": name, "alpha": alpha, "raw": raw, "before": before, "after": after}
        ),
        file=errors,
    )
    return d.cpu(), h.cpu()


@torch.inference_mode()
def main():
    model = Path(os.environ["MODEL"])
    raw = Path(os.environ["Z"]) / "raw"
    dest = Path(os.environ["INT4_CAL_DIR"])
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    torch.backends.cuda.matmul.allow_tf32 = False
    stats = {}
    with (
        (dest / "aware.jsonl").open("x") as candidates,
        (dest / "refit4.jsonl").open("x") as errors,
    ):
        for layer in range(64):
            for name, pieces in parts(layer).items():
                samples = [
                    torch.load(
                        raw / f"{j}-{layer}-{name}.cal", map_location="cpu", weights_only=True
                    )
                    for j in range(8)
                ]
                w = weight(model, index, layer, pieces)
                d, h = estimate(layer, name, w, samples, candidates, errors)
                key = f"{layer}.{name}."
                stats[key + "scale"] = d
                stats[key + "weight"] = h
                del w
            print(f"校准层 {layer + 1}/64", flush=True)
    file = dest / "calibration.safetensors"
    save_file(stats, str(file), metadata=aware4.model_identity(model))
    (dest / "calibration.sha256").write_text(aware4.digest(file) + "  " + file.name + "\n")


if __name__ == "__main__":
    main()
