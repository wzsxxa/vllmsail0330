"""Compare matched SSE runs and summarize optional 4-step kernel traces."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
from statistics import median


def read(mode):
    root = Path(".local") / mode
    rows = []
    for i in range(5):
        row = json.loads((root / f"run{i}.json").read_text())
        assert row["tokens"] == len(row.pop("arrivals_ms")) == 256
        rows.append(row)
    result = dict(rows=rows, median_tps=median(r["decode_tps"] for r in rows))
    for path in root.glob("middle/decode_128_131*.gz"):
        events = json.load(gzip.open(path))["traceEvents"]
        kernels = [e for e in events if e.get("cat") == "kernel"]
        steps = [e for e in events if e.get("cat") == "gpu_user_annotation"
                 and e["name"].endswith("_forward")]
        assert {e["name"] for e in steps} == {f"step_{i}_forward" for i in range(128,132)}
        # Keep only device timing and kernel names in the shared trace.
        origin = min(e["ts"] for e in kernels + steps)
        clean = [dict(name=e["name"], cat=e["cat"], ts=e["ts"]-origin,
                      dur=e["dur"], pid=0, tid=e["tid"], ph="X", args={"grid": e.get("args", {}).get("grid")}) for e in kernels + steps]
        with gzip.open(f"experiments/{mode}.json.trace.gz", "wt") as f:
            json.dump({"traceEvents": clean}, f)
        stats = {}
        for key in ["", "gemvt_op", "_dot", "FlashAttnFwdSm80", "FlashAttnFwdCombine", "unified_attention", "reduce_segments"]:
            ds = [e["dur"] for e in kernels if key in e["name"]]
            stats[key or "all"] = dict(count_per_step=len(ds)/4, us_per_step=sum(ds)/4)
        result["trace"] = stats
    return result


if __name__ == "__main__":
    base, *modes = sys.argv[1:]
    data = {name: read(name) for name in [base, *modes]}
    for name, test in data.items():
        pairs = list(zip(data[base]["rows"], test["rows"], strict=True))
        gains = [100*(b["decode_tps"]/a["decode_tps"]-1) for a,b in pairs]
        identical = [a["token_sha256"] == b["token_sha256"] for a,b in pairs]
        test.update(paired_pct=gains, identical=identical)
        ids = [Path(".local") / m / "last_ids.json" for m in (base, name)]
        if all(p.exists() for p in ids):
            for p, row in zip(ids, pairs[-1]):
                assert hashlib.sha256(p.read_bytes()).hexdigest() == row["token_sha256"]
            left, right = (json.loads(p.read_text()) for p in ids)
            diff = [i for i, (a, b) in enumerate(zip(left, right, strict=True), 1) if a != b]
            test["run4_output"] = dict(first_difference=diff[0] if diff else None,
                                        differing_positions=len(diff))
            print(name, test["run4_output"])
        print(name, round(test["median_tps"],4), [round(g,3) for g in gains], sum(identical))
        if "trace" in test:
            print(test["trace"])
    Path(f"experiments/{base}.json").write_text(json.dumps(data, indent=2)+"\n")
