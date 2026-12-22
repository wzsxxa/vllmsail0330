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
from gemv_adapter.shapes import PROJECTIONS

POST = "triton_red_fused__to_copy_add_fused_add_rms_norm_1"
NEXT = "triton_red_fused__to_copy_add_fused_add_rms_norm_3"
GATE = "triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_silu_0"


def export(src, out, mode, *, batched=False):
    log = (src / "server.log").read_text()
    assert "Using AttentionBackendEnum.FLASH_ATTN backend." in log
    assert "Using FlashAttention version 3" in log
    marker = "Installed multi-row projection kernels" if batched else "Installed GEMV only (mv)"
    assert (marker in log) == (mode == "gemv")
    assert "Packed 48 GDN projections" not in log
    timing = []
    for i in range(8):
        row = json.loads((src / f"p{i}.json").read_text())
        times = row.pop("times")
        assert len(row.pop("ids")) == len(times) == 256
        row["elapsed_ms"] = times[-1] - times[0]
        timing.append(row)
    rows = [json.loads(l) for l in (src / "gsm8k.jsonl").read_text().splitlines()]
    gsm8k.TEST = src.parent / "test.jsonl"
    for row, (i, _, gold) in zip(rows, islice(gsm8k.dataset(), 20), strict=True):
        assert row["id"] == i and row["gold"] == gold
        assert gsm8k.extract(row.pop("text")) == row["prediction"]
    data = dict(mode=mode, device=(src / "device").read_text(), backend="FLASH_ATTN",
                speed=timing, gsm8k=rows)
    (out / (mode + ".json")).write_text(json.dumps(data, indent=2) + "\n")

    if batched:
        assert json.loads((src / "batch1.json").read_text()) == [[1]] * 4
        path = src / "batch1.json.gz"
    else:
        path, = (src / "sample").glob("decode_128_131*.gz")
    with gzip.open(path) as f:
        events = json.load(f)["traceEvents"]
    ops = [e for e in events if e.get("cat") == "kernel" or
           (e.get("cat") == "gpu_user_annotation" and (e["name"].startswith("decode_1_") if batched else e["name"].endswith("_forward")))]
    start = min(e["ts"] for e in ops)
    keep = ("grid", "block", "registers per thread")
    slim = [dict(name=e["name"], cat=e["cat"], ph="X", pid=0, tid=e["tid"],
                 ts=e["ts"] - start, dur=e["dur"],
                 args={k: e["args"][k] for k in keep if k in e.get("args", {})}) for e in ops]
    (out / (mode + ".trace.json.gz")).write_bytes(
        gzip.compress(json.dumps({"traceEvents": slim}).encode(), mtime=0))


def classify(step, mode, *, batched=False):
    # Output and down share a 5120-block launch in the hand version. Use the
    # layer order and check ALL grid sizes to avoid counting these twice.
    mv = "_rows_mv" if batched else "_mv"
    tag = "project_rows" if batched else "striped_mv"
    counts = Counter(e["name"] for e in step)
    # Inductor appends names of adjacent operators to its own kernels.
    # Canonicalize only these suffixes. Count GEMV below by exact kernel name.
    def canonical(name):
        # project_rows may appear mid-name with a trailing view on the gate.
        if f"_{tag}_" in name:
            name = name.replace(f"_{tag}_", "_").replace("_silu_view_", "_silu_")
        return name

    names = Counter(canonical(e["name"]) for e in step)
    assert names[POST] == names[NEXT] == names["triton_poi_fused_mul_silu_slice_2"] == 64
    assert names[GATE] == 48
    assert not any(counts[n] for n in ("_residual_rms", "_gate_rms", "_swiglu"))
    assert sum("FlashAttnFwd" in e["name"] for e in step) == 32
    assert not any("kernel_unified_attention" in e["name"] for e in step)
    ops = [e for e in step if "gemvt_op" in e["name"] or e["name"] == mv]
    assert len(ops) == 305
    assert counts[mv] == (208 if mode == "gemv" else 0)
    events = iter(ops)
    elapsed = Counter()

    def take(name, vendor_grid):
        op = next(events)
        hand = mode == "gemv" and name in PROJECTIONS
        grid = PROJECTIONS[name][0] if hand else vendor_grid
        assert (op["name"] == mv) == hand, (name, op["name"])
        assert op["args"]["grid"][0] == grid, (name, op["args"])
        elapsed[name] += op["dur"]

    for layer in range(64):
        if (layer + 1) % 4 == 0:
            take("attention_qkv", 7168)
        else:
            take("qkvz", 8192)
            take("ba", 96)
        take("output", 2560)
        take("gate_up", 17408)
        take("down", 5120)
    take("head", 124160)
    assert next(events, None) is None
    elapsed["selected"] = sum(elapsed[key] for key in PROJECTIONS)
    elapsed["kernels"] = len(step)
    return elapsed


def trace(out, mode, *, batched=False):
    with gzip.open(out / (mode + ".trace.json.gz")) as f:
        events = json.load(f)["traceEvents"]
    spans = sorted((e["ts"], e["name"]) for e in events if e["cat"] == "gpu_user_annotation")
    expected = ([f"decode_1_{i}" for i in range(12, 16)] if batched else
                [f"step_{i}_forward" for i in range(128, 132)])
    assert [n for _, n in spans] == expected
    starts = [t for t, _ in spans]
    stats = []
    for begin, end in zip(starts, starts[1:] + [float("inf")]):
        step = sorted((e for e in events if e["cat"] == "kernel" and begin-.01 <= e["ts"] < end-.01),
                      key=lambda e: e["ts"])
        stats.append(classify(step, mode, batched=batched))
    result = {k: mean(row[k] for row in stats) for k in stats[0]}
    print(mode, "per step (timings in us)", result)
    return result


def check(out, mode, *, batched=False):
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
    trace(out, mode, batched=batched)
    print(mode, "GSM8K", sum(r["correct"] for r in rows), "/20",
          "wrong", [r["id"] for r in rows if not r["correct"]],
          "unparsed", [r["id"] for r in rows if r["prediction"] is None],
          "truncated", [r["id"] for r in rows if r["finish"] == "length"])
    return data


def report(run, publish):
    if not re.fullmatch(r"[A-Za-z0-9_]+", run):
        raise ValueError("Invalid run name")
    out = ROOT / "results" / run
    modes = ("baseline", "gemv")
    if publish:
        out.mkdir(exist_ok=True, parents=True)
        for mode in modes:
            export(LOCAL / f"{mode}-{run}", out, mode)
        (out / "micro.json").write_bytes((LOCAL / "micro.json").read_bytes())
    a, b = (check(out, m) for m in modes)
    micro = json.loads((out / "micro.json").read_text())
    assert micro["device"] == a["device"] == b["device"]
    assert micro["weights"] == 8 and micro["inputs_per_weight"] == 16
    for key, (n, k, groups, calls) in PROJECTIONS.items():
        row = micro["results"][key]
        assert row["shape"] == [n,k] and row["groups"] == groups and row["calls_per_step"] == calls
        quality = row["quality"]
        assert quality["native_vs_hand"]["elements"] == n*128
        assert quality["sequential_vs_hand"]["different"] == 0
        for method in ("native", "hand", "sequential"):
            values = row["samples_us"][method]
            assert len(values) == 14 and min(values) > 0 and median(values) == row["median_us"][method]
        print(key, row["median_us"], quality["native_vs_hand"])
    compare(a, b)


def compare(a, b):
    pairs = list(zip(a["speed"], b["speed"], strict=True))
    assert all(x["prompt_hash"] == y["prompt_hash"] for x, y in pairs)
    u, v = (median(r["tps"] for r in d["speed"]) for d in (a, b))
    gains = [100 * (y["tps"]/x["tps"] - 1) for x, y in pairs]
    print("tok/s", u, v, "gain %", 100 * (v/u - 1), "delta us", 1e6/u - 1e6/v)
    print("pair gains %", gains, "same sequences", sum(x["output_hash"] == y["output_hash"] for x,y in pairs))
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
