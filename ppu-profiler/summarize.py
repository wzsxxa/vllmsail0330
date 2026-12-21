"""Check exact worker markers, strip machine metadata and publish trace summaries."""
import gzip
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
OUT = ROOT / "results"


def publish(path, steps):
    with gzip.open(path, "rt") as f:
        trace = json.load(f)
    for key in ("host_name", "traceName", "trace_id"):
        trace.pop(key, None)
    events = trace["traceEvents"]
    for event in events:
        event.get("args", {}).pop("kernel_file", None)
    ranges = sorted((e for e in events if e.get("cat") == "user_annotation"
                     and e["name"].startswith("step_")), key=lambda e: e["ts"])
    expected = [f"step_{i}_{kind}" for i in steps for kind in ("forward", "sample")]
    if [e["name"] for e in ranges] != expected:
        raise ValueError(f"Unexpected marker sequence in {path}")
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    if not kernels:
        raise ValueError(f"No hardware kernels in {path}")
    device = [e for e in events if e.get("cat") == "gpu_user_annotation"]
    gpu = []
    for i in steps:
        fwd, = [e for e in device if e["name"] == f"step_{i}_forward"]
        sample = max((e for e in device if e["name"] == f"step_{i}_sample"),
                     key=lambda e: e["dur"])
        gpu.append(dict(step=i, forward_ms=fwd["dur"]/1000, sample_ms=sample["dur"]/1000,
                        start_ms=(fwd["ts"]-kernels[0]["ts"])/1000,
                        span_ms=(sample["ts"]+sample["dur"]-fwd["ts"])/1000))
    for prev, cur in zip(gpu, gpu[1:]):
        prev["next_start_ms"] = cur["start_ms"]-prev["start_ms"]
    dest = OUT / path.parent.name / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt") as f:
        json.dump(trace, f, separators=(",", ":"))
    return dict(device_steps=gpu, file=str(dest.relative_to(OUT)), steps=list(steps),
                kernels=len(kernels), first_to_last_kernel_ms=(
                    max(e["ts"] + e["dur"] for e in kernels) - kernels[0]["ts"])/1000,
                cpu_markers_ms={e["name"]: e["dur"]/1000 for e in ranges})


def main():
    runs = []
    for name in ("base0", "base1", "base2", "early", "middle", "primed"):
        row = json.loads((LOCAL / f"{name}.json").read_text())
        times = row["arrivals_ms"]
        if len(times) != 256:
            raise ValueError(name)
        row["arrival_gaps_ms"] = {str(i): times[i]-times[i-1] for i in
                                  (1, 2, 3, 4, 128, 129, 130, 131)}
        if name in ("early", "middle", "primed"):
            start, end = {"early": (1,4), "middle": (128,131), "primed": (121,131)}[name]
            row["traces"] = [
                publish(LOCAL/name/"prefill_rank0.pt.trace.json.gz", [0]),
                publish(LOCAL/name/f"decode_{start}_{end}_rank0.pt.trace.json.gz",
                        range(start, end+1))]
        runs.append(row)
    report = dict(prompt_tokens=24, generation_tokens=256,
                  baseline_median_tps=statistics.median(r["decode_tps"] for r in runs[:3]),
                  runs=runs)
    (OUT/"benchmark.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
