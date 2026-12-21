"""Check published measurements without a PPU, vLLM or a model checkpoint."""
import gzip
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent / "experiments"
for name in ("base", "base-3", "base-final", "base-r"):
    runs = json.loads((root / f"{name}.json").read_text())
    baseline = runs[name]
    for mode, run in runs.items():
        rows = run["rows"]
        assert len(rows) == 5
        assert median(r["decode_tps"] for r in rows) == run["median_tps"]
        assert all(r["tokens"] == 256 and abs(r["tpot_ms"]*r["decode_tps"]-1000) < 1e-6
                   for r in rows)
        assert run["identical"] == [a["token_sha256"] == b["token_sha256"]
                                     for a,b in zip(baseline["rows"], rows)]
        assert run["paired_pct"] == [100*(b["decode_tps"]/a["decode_tps"]-1)
                                      for a,b in zip(baseline["rows"], rows)]
        gain = 100*(run["median_tps"]/baseline["median_tps"]-1)
        print(f'{mode:12} {run["median_tps"]:.4f} tok/s {gain:+.3f}% '
              f'{sum(run["identical"])}/5 identical')
        if mode == "base" and "trace" not in run:
            continue
        with gzip.open(root / f"{mode}.json.trace.gz") as f:
            events = json.load(f)["traceEvents"]
        steps = sorted(e["ts"] for e in events if e["cat"] == "gpu_user_annotation")
        assert len(steps) == 4
        for start, end in zip(steps, steps[1:] + [float("inf")]):
            kernels = [e["name"] for e in events if e["cat"] == "kernel"
                       and start-.01 <= e["ts"] < end-.01]
            for k, v in run["trace"].items():
                assert sum(k == "all" or k in n for n in kernels) == v["count_per_step"], (mode,k)
            if mode.startswith("pack"):
                assert sum("gemvt_op" in n for n in kernels) == 257
            if mode.startswith("triton"):
                assert sum("unified_attention" in n for n in kernels) == 16
            if mode == "out":
                assert sum("_dot" in n for n in kernels) == 64
