"""Run from a fresh process with the installed plugin visible to vLLM."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from vllm.plugins import load_general_plugins

CHECKPOINT = Path(__file__).resolve().parents[1] / "gemmmodel"


@torch.inference_mode()
def load_model():
    config = json.loads((CHECKPOINT / "config.json").read_text())
    load_general_plugins()
    from vllm import ModelRegistry
    from vllm.platforms import current_platform

    if type(current_platform).__module__ != "vllm_sail.platform":
        raise RuntimeError(f"Expected SAIL PPU platform, got {type(current_platform)}")
    device = torch.device("cuda:0")
    print("[PASS] SAIL platform:", type(current_platform), torch.cuda.get_device_name(0))

    if "GemmModel" not in ModelRegistry.get_supported_archs():
        raise RuntimeError("GemmModel missing. Check plugin installation and VLLM_PLUGINS.")
    # For an exact registered name, vLLM 0.33 only reads model_impl here.
    # This deliberately skips the engine's full ModelConfig and tokenizer.
    cls, arch = ModelRegistry.resolve_model_cls(
        config["architectures"], SimpleNamespace(model_impl="vllm")
    )
    if (arch, cls.__module__, cls.__name__) != ("GemmModel", "ppumodeladapter.gemm", "GemmModel"):
        raise RuntimeError(f"Unexpected resolution: {arch} -> {cls}")
    print("[PASS] ModelRegistry:", arch, "->", cls)

    model = cls(config["input_dim"], config["output_dim"])
    state = load_file(str(CHECKPOINT / "model.safetensors"), device="cpu")
    weight = state["weight"]
    if weight.shape != (2048, 1024) or weight.dtype != torch.float32:
        raise ValueError("Expected FP32 weight[2048, 1024]")
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    print("[PASS] Loaded weight:", tuple(weight.shape), weight.dtype, model.weight.device)

    return model, device, weight


@torch.inference_mode()
def main() -> None:
    model, device, weight = load_model()
    rng = torch.Generator().manual_seed(42)
    for shape in [(2048,), (1, 2048), (8, 2048), (2, 3, 2048)]:
        x = torch.randn(shape, generator=rng, dtype=torch.float32)
        expected = (x.double() @ weight.double()).float()
        result = model(x.to(device))
        if result.device != device or result.shape != (*shape[:-1], 1024):
            raise RuntimeError(f"Unexpected output: {result.shape} on {result.device}")
        actual = result.cpu()
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        error = (actual - expected).abs().max().item()
        print(f"[PASS] {shape} -> {tuple(result.shape)}  max_abs_error={error:.3g}")

    try:
        model(torch.zeros(2047, device=device))
    except ValueError as exc:
        print("[PASS] Rejected wrong input:", exc)
    else:
        raise AssertionError("Invalid input dimension accepted")


if __name__ == "__main__":
    main()
