"""Export run data and independently verify published trace, timing and scores."""
import argparse
from collections import Counter
import gzip
from itertools import islice
import json
from pathlib import Path
import re
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
sys.path.insert(0, str(ROOT.parent))
from gdn_pack import gsm8k

POST = "triton_red_fused__to_copy_add_fused_add_rms_norm_1"
NEXT = "triton_red_fused__to_copy_add_fused_add_rms_norm_3"
GATE = "triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_silu_0"


def export(src, out, mode):
    log = (src / "server.log").read_text()
    assert "Using AttentionBackendEnum.FLASH_ATTN backend." in log
    assert "Using FlashAttention version 3" in log
    assert ("Installed residual and gated RMSNorm only" in log) == (mode == "norm")
    assert "Packed 48 GDN projections" not in log
    if mode == "baseline":
        cache = Path(re.search(r"Using cache directory: (.+) for vLLM", log)[1])
        artifact = (cache / "artifact_compile_range_1_2048_subgraph_1").read_bytes()
        for p in ("gate", "post", "next_input"):
            body = (ROOT / "generated" / (p + ".py")).read_bytes().strip()
            assert body in artifact, f"Generated code changed: {p}"

    timing = []
    for i in range(8):
        row = json.loads((src / f"p{i}.json").read_text())
        times = row.pop("times")
        assert len(row.pop("ids")) == len(times) == 256
        row["elapsed_ms"] = times[-1] - times[0]
        timing.append(row)
    rows = [json.loads(l) for l in (src / "gsm8k.jsonl").read_text().splitlines()]
    gsm8k.TEST = LOCAL / "test.jsonl"
    for row, (i, _, gold) in zip(rows, islice(gsm8k.dataset(), 20), strict=True):
        assert row["id"] == i and row["gold"] == gold
        assert gsm8k.extract(row.pop("text")) == row["prediction"]
    data = dict(mode=mode, device=(src / "device").read_text(), backend="FLASH_ATTN",
                speed=timing, gsm8k=rows)
    (out / (mode + ".json")).write_text(json.dumps(data, indent=2) + "\n")

    path, = (src / "sample").glob("decode_128_131*.gz")
    with gzip.open(path) as f:
        events = json.load(f)["traceEvents"]
    ops = [e for e in events if e.get("cat") == "kernel" or
           (e.get("cat") == "gpu_user_annotation" and e["name"].endswith("_forward"))]
    start = min(e["ts"] for e in ops)
    keep = ("grid", "block", "registers per thread")
    slim = [dict(name=e["name"], cat=e["cat"], ph="X", pid=0, tid=e["tid"],
                 ts=e["ts"] - start, dur=e["dur"],
                 args={k: e["args"][k] for k in keep if k in e.get("args", {})}) for e in ops]
    (out / (mode + ".trace.json.gz")).write_bytes(
        gzip.compress(json.dumps({"traceEvents": slim}).encode(), mtime=0))


def trace(out, mode):
    with gzip.open(out / (mode + ".trace.json.gz")) as f:
        events = json.load(f)["traceEvents"]
    spans = sorted((e["ts"], e["name"]) for e in events if e["cat"] == "gpu_user_annotation")
    assert [n for _, n in spans] == [f"step_{i}_forward" for i in range(128, 132)]
    starts = [t for t, _ in spans]
    stats = []
    for begin, end in zip(starts, starts[1:] + [float("inf")]):
        step = [e for e in events if e["cat"] == "kernel" and begin-.01 <= e["ts"] < end-.01]
        assert sum("FlashAttnFwd" in e["name"] for e in step) == 32
        assert not any("kernel_unified_attention" in e["name"] for e in step)
        grids = Counter(e["args"]["grid"][0] for e in step if "gemvt_op" in e["name"])
        assert sum(grids.values()) == 305 and grids[8192] == grids[96] == 48 and not grids[8240]
        counts = Counter(e["name"] for e in step)
        if mode == "baseline":
            assert counts[POST] == counts[NEXT] == 64 and counts[GATE] == 48
            assert not counts["_residual_rms"] and not counts["_gate_rms"]
        else:
            assert counts["_residual_rms"] == 128 and counts["_gate_rms"] == 48
            assert not counts[POST] and not counts[NEXT] and not counts[GATE]
        for e in step:
            if e["name"] in (GATE, "_gate_rms", POST, NEXT, "_residual_rms"):
                expected = {GATE: (6, 64), "_gate_rms": (48, 32)}.get(e["name"], (1, 512))
                assert (e["args"]["grid"][0], e["args"]["block"][0]) == expected
        residual = sum(e["dur"] for e in step if e["name"] in (POST, NEXT, "_residual_rms"))
        gate = sum(e["dur"] for e in step if e["name"] in (GATE, "_gate_rms"))
        stats.append((len(step), residual, gate))
    print(mode, "kernels/step, residual us/step, gate us/step", tuple(map(mean, zip(*stats))))


def check(out, mode):
    data = json.loads((out / (mode + ".json")).read_text())
    assert data["mode"] == mode and data["backend"] == "FLASH_ATTN"
    assert len(data["speed"]) == 8
    for i, row in enumerate(data["speed"]):
        assert row["name"] == f"p{i}" and row["n"] == 256
        assert abs(row["tps"] - 255000 / row["elapsed_ms"]) < 1e-8
    rows = data["gsm8k"]
    assert len(rows) == 20
    for i, row in enumerate(rows, 1):
        assert i == row["id"] and row["correct"] == gsm8k.matches(row["prediction"], row["gold"])
        assert row["finish"] in ("stop", "length") and 0 < row["tokens"] <= gsm8k.LIMIT
    trace(out, mode)
    print(mode, "GSM8K", sum(r["correct"] for r in rows), "/20",
          "wrong", [r["id"] for r in rows if not r["correct"]],
          "unparsed", [r["id"] for r in rows if r["prediction"] is None],
          "truncated", [r["id"] for r in rows if r["finish"] == "length"])
    return data


def report(run, publish):
    if not re.fullmatch(r"[A-Za-z0-9_]+", run):
        raise ValueError("Invalid run name")
    out = ROOT / "results" / run
    modes = ("baseline", "norm")
    if publish:
        out.mkdir(exist_ok=True, parents=True)
        for mode in modes:
            export(LOCAL / f"{mode}-{run}", out, mode)
        (out / "micro.json").write_bytes((LOCAL / "micro.json").read_bytes())
    a, b = (check(out, m) for m in modes)
    micro = json.loads((out / "micro.json").read_text())
    assert micro["device"] == a["device"] == b["device"]
    for key, row in micro["quality"].items():
        assert row["original_vs_hand"]["elements"] == 256 * (6144 if key == "gate" else 5120)
        print(key, row["original_vs_hand"])
    print("same intermediate", micro["same_intermediate_next"])
    assert micro["residual_check"]["different"] == 0
    assert micro["same_intermediate_sum"]["different"] == 0
    pairs = list(zip(a["speed"], b["speed"], strict=True))
    assert all(x["prompt_hash"] == y["prompt_hash"] for x, y in pairs)
    u, v = (median(r["tps"] for r in d["speed"]) for d in (a, b))
    gains = [100 * (y["tps"]/x["tps"] - 1) for x, y in pairs]
    print("tok/s", u, v, "gain %", 100 * (v/u - 1), "delta us", 1e6/u - 1e6/v)
    print("pair gains %", gains)
    qa = list(zip(a["gsm8k"], b["gsm8k"], strict=True))
    assert all(x["prompt_sha256"] == y["prompt_sha256"] and x["gold"] == y["gold"] for x, y in qa)
    print("same completions", sum(x["output_sha256"] == y["output_sha256"] for x, y in qa))
    print("changed predictions", [(x["id"], x["prediction"], y["prediction"])
                                  for x, y in qa if x["prediction"] != y["prediction"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    report(args.run, args.export)
