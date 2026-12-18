"""Capture three serialized forwards, excluding setup, warmup and copies."""
import json
import tempfile
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from verify_gemm import load_model

OUT = Path(__file__).resolve().parents[1] / "profiles" / "gemm_ppu.json"


@torch.inference_mode()
def main():
    model, device, weight = load_model()
    rng = torch.Generator().manual_seed(42)
    inputs = [torch.randn(n, 2048, generator=rng).to(device) for n in (128, 1024, 8192)]
    for _ in range(5):
        for x in inputs:
            model(x)
    torch.cuda.synchronize(device)

    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    # Prime tracing itself in a separate capture.
    with profile(activities=activities, record_shapes=True):
        with record_function("warmup"), torch.cuda.nvtx.range("warmup"):
            model(inputs[0])
            torch.cuda.synchronize(device)

    outputs = []
    with profile(activities=activities, record_shapes=True) as prof:
        for i, x in enumerate(inputs, 1):
            label = f"GemmModel.forward #{i} [{x.size(0)},2048]"
            with record_function(label), torch.cuda.nvtx.range(label):
                outputs.append(model(x))
                torch.cuda.synchronize(device)

    for x, y in zip(inputs, outputs, strict=True):
        reference = x.cpu().double() @ weight.double()
        error = (reference.float() - y.cpu()).abs().max()
        print(x.shape, y.shape, 'max_abs_error', error.item())
        torch.testing.assert_close(y.cpu(), reference.float(), atol=1e-4, rtol=1e-4)

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(raw))
        trace = json.loads(raw.read_text())
    trace.pop("host_name", None)
    trace.pop("traceName", None)
    events = trace["traceEvents"]
    for category in ("user_annotation", "gpu_user_annotation"):
        spans = [e for e in events if e.get("cat") == category
                 and e["name"].startswith("GemmModel.forward")]
        if len(spans) != len(inputs):
            raise RuntimeError(f"Missing forward ranges: {category} {len(spans)}")
        for span in sorted(spans, key=lambda e: e["ts"]):
            print(category, span["name"], span["dur"], "us")
    kernels = [e for e in events if e.get("cat") == "kernel"]
    if not kernels:
        raise RuntimeError("No device kernels recorded")
    for event in kernels:
        print(event["name"].split("_")[0], event["dur"], "us")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(trace, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
