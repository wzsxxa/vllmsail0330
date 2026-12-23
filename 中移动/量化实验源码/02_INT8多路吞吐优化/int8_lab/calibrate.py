"""为每个物理投影测量六组缩放指数的 W8A8 和 W8A16 输出相对误差。"""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import lowbit, smooth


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


def estimate(layer, name, weight, samples, candidates):
    # 峰值取前四条序列的全部 token。每条序列另取 32 行用于比较输出。
    maxima = torch.stack([v["amax"] for v in samples[:4]]).amax(0).contiguous()
    a = maxima.cuda().float()
    x = torch.cat([v["test"] for v in samples]).cuda().float()
    wt = weight.float()
    ref = x @ wt.T
    for alpha in smooth.ALPHAS:
        d = smooth.scale(a, wt, alpha)
        z, c = lowbit.encode(wt * d, 8, wt.shape[1])
        q = x / d
        m = q.abs().amax(1, keepdim=True).clamp(min=1.0e-8) / 127
        yi = (q / m).round().clamp(-127, 127) @ z.float().T
        y = yi * m * c.T.float()
        y16 = q @ z.float().T * c.T.float()
        entry = {"i": layer, "name": name, "alpha": alpha}
        for key, span in (("fit", slice(0, 128)), ("eval", slice(128, 256))):
            for bits, res in ((8, y), (16, y16)):
                entry[key + str(bits)] = ((res[span] - ref[span]).norm() / ref[span].norm()).item()
        print(json.dumps(entry), file=candidates, flush=True)
    return maxima


@torch.inference_mode()
def main():
    model = Path(os.environ["MODEL"])
    raw = Path(os.environ["Z"]) / "raw"
    dest = Path(os.environ["INT8_CAL_DIR"])
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    torch.backends.cuda.matmul.allow_tf32 = False
    stats = {}
    with (dest / "smooth.jsonl").open("x") as candidates:
        for layer in range(64):
            for name, pieces in parts(layer).items():
                samples = [
                    torch.load(
                        raw / f"{j}-{layer}-{name}.cal", map_location="cpu", weights_only=True
                    )
                    for j in range(8)
                ]
                w = weight(model, index, layer, pieces)
                stats[f"{layer}.{name}.max"] = estimate(layer, name, w, samples, candidates)
                del w
            print(f"校准层 {layer + 1}/64", flush=True)
    file = dest / "calibration.safetensors"
    save_file(stats, str(file), metadata=smooth.model_identity(model))
    (dest / "calibration.sha256").write_text(smooth.digest(file) + "  " + file.name + "\n")


if __name__ == "__main__":
    main()
