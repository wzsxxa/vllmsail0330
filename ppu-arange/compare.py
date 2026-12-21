"""Compare matched greedy streams and count actual PPU kernel events per step."""
import gzip
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def trace(path, start):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    for key in ("host_name", "traceName", "trace_id"):
        data.pop(key, None)
    events = data["traceEvents"]
    for e in events:
        e.get("args", {}).pop("kernel_file", None)
    kernels = sorted([e for e in events if e.get("cat") == "kernel"], key=lambda e:e["ts"])
    spans = {e["name"]: e for e in events if e.get("cat") == "gpu_user_annotation"
             and e["name"].endswith("_forward")}
    rows = []
    for i in range(start, start+4):
        begin = spans[f"step_{i}_forward"]["ts"]
        end = spans[f"step_{i+1}_forward"]["ts"] if i < start+3 else float("inf")
        group = [e for e in kernels if begin-.01 <= e["ts"] < end-.01]
        aranges = [e for e in group if "arange_cuda_out" in e["name"]]
        pairs = [a for a,b in zip(group,group[1:]) if "arange_cuda_out" in a["name"]
                 and "gating_delta_kernel_packed" in b["name"]]
        rows.append(dict(step=i, kernels=len(group), arange=len(aranges), paired=len(pairs),
                         delta=sum("gating_delta_kernel_packed" in e["name"] for e in group),
                         paired_us=sum(e["dur"] for e in pairs),
                         gemv_us=sum(e["dur"] for e in group if "gemvt_op" in e["name"]),
                         kernel_us=sum(e["dur"] for e in group),
                         span_us=group[-1]["ts"]+group[-1]["dur"]-group[0]["ts"]))
    if sum(r["kernels"] for r in rows) != len(kernels):
        raise ValueError("Missing events outside the four windows")
    target = OUT / path.parents[1].name
    target.mkdir(parents=True, exist_ok=True)
    with gzip.open(target/path.name, "wt") as f:
        json.dump(data, f, separators=(",", ":"))
    return rows


def collect(mode):
    local = ROOT / ".local" / mode
    requests = {}
    for name in ("run0","run1","run2","run3","run4","early","middle"):
        row = json.loads((local/f"{name}.json").read_text())
        row.pop("arrivals_ms")
        requests[name] = row
    rate = [v["decode_tps"] for k,v in requests.items() if k.startswith("run")]
    return dict(requests=requests, median_tps=statistics.median(rate),
                median_tpot_ms=1000/statistics.median(rate),
                early=trace(local/"early/decode_1_4_rank0.pt.trace.json.gz", 1),
                middle=trace(local/"middle/decode_128_131_rank0.pt.trace.json.gz",128))


if __name__ == "__main__":
    base, cached = collect("base"), collect("cached")
    for key, row in base["requests"].items():
        if row["token_sha256"] != cached["requests"][key]["token_sha256"]:
            raise ValueError(f"Token mismatch at {key}")
    for name in ("early", "middle"):
        for a,b in zip(base[name],cached[name],strict=True):
            print(name,a,b)
            if not (a["paired"] == a["delta"] == b["delta"] == 48
                    and b["paired"] == 0 and a["arange"]-b["arange"] == 48):
                raise ValueError("Expected 48 fewer arange launches")
    print(base["median_tps"], cached["median_tps"])
    (OUT/"comparison.json").write_text(json.dumps(
        dict(base=base, cached=cached, identical_token_streams=True),indent=2)+"\n")
