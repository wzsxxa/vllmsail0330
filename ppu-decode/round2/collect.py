"""Save auditable timing data and remove host, path and runtime info from traces."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
OUT = ROOT / "results"


def pick(name):
    # Inductor often embeds adjacent op names (e.g. striped_mv) in unrelated kernels.
    if name == "_stride":
        return "stride"
    if name == "_tile_mv":
        return "tile_mv"
    if name == "_mv":
        return "mv"
    matchers = {
        "gemv": "gemvt_op",
        "swiglu": "_swiglu",
        "gate_rms": "_gate_rms",
        "residual_rms": "_residual_rms",
        "pack_copy": "clone_split_with_sizes",
        "flash": "FlashAttnFwd",
        "unified": "kernel_unified_attention",
        "combine": "reduce_segments",
        "gdn": "gating_delta_kernel_packed",
        "conv": "_causal_conv1d_update_kernel",
        "conv_clear": "_conv_clear",
        "arange": "arange_cuda_out",
        "clear": "fused_zeros",
        "rms": "fused_add_rms_norm",
        "gate": "mul_silu_slice",
    }
    return next((key for key, pattern in matchers.items() if pattern in name), "other")


def trace(src, tag):
    path, = src.glob("sample/decode_128_131*.gz")
    with gzip.open(path) as f:
        events = json.load(f)["traceEvents"]
    spans = [e for e in events if e.get("cat") == "gpu_user_annotation"
             and e["name"].endswith("_forward")]
    assert {e["name"] for e in spans} == {f"step_{i}_forward" for i in range(128,132)}
    starts = sorted(e["ts"] for e in spans)
    kernels = sorted([e for e in events if e.get("cat")=="kernel"], key=lambda e:e["ts"])
    base = min(starts[0], kernels[0]["ts"])
    simple = [dict(name=e["name"], cat=e["cat"], ph="X", pid=0, tid=e["tid"],
                   ts=e["ts"]-base, dur=e["dur"], args={"grid":e.get("args",{}).get("grid")})
              for e in spans + kernels]
    dest = OUT / (tag + ".trace.json.gz")
    dest.write_bytes(gzip.compress(json.dumps({"traceEvents":simple}).encode(),mtime=0))
    rows = []
    for begin,end in zip(starts,starts[1:]+[float("inf")]):
        group = [k for k in kernels if begin-.01 <= k["ts"] < end-.01]
        counts = collections.Counter(pick(e["name"]) for e in group)
        us = collections.Counter()
        for e in group:
            us[pick(e["name"])] += e["dur"]
        rows.append(dict(kernels=len(group), counts=counts, us=us))
    return rows


def quality(src):
    if not (src/"replay.json").exists():
        return None
    data = json.loads((src/"replay.json").read_text())
    rows = [r for prompt in data.values() for r in prompt["decode"]]
    assert len(rows) == 3*159
    hashes = []
    for i in (0,3,6):
        with (src/f"p{i}.npy").open("rb") as raw:
            hashes.append(hashlib.file_digest(raw, "sha256").hexdigest())
    return dict(logits_npy_sha256=hashes, n=len(rows), agree=sum(r["agree"] for r in rows),
                match=sum(r["match"] for r in rows), mean_kl=mean(r["kl"] for r in rows),
                max_kl=max(r["kl"] for r in rows),
                nll_delta=mean(r["nll"]-r["ref_nll"] for r in rows),
                prefill=[prompt["prefill"] for prompt in data.values()])


def collect(tag):
    src = LOCAL / tag
    data = json.loads((src/"results.json").read_text())
    assert len(data['speed']) == 8
    for row in data['speed']:
        p = row["name"]+".json"
        detail = json.loads((src/p).read_text())
        assert len(detail["times"]) == row["n"] == len(detail["ids"]) == 256
        row["elapsed_ms"] = detail["times"][-1]-detail["times"][0]
        # Store just the IDs for these original, public prompts.
        row["ids"] = detail["ids"]
    data.update(median_tps=median(r["tps"] for r in data["speed"]),
                correct=sum(r["correct"] for r in data["checks"]),
                trace=trace(src,tag), replay=quality(src))
    (OUT / (tag+".json")).write_text(json.dumps(data,ensure_ascii=False)+"\n")
    return data


def brief(d):
    print(d["tag"], "card",d["device"],round(d["median_tps"],4),
          d["correct"], "eos",sum(r["eos"] is not None for r in d["speed"]),
          d["trace"][0]["kernels"],dict(d["trace"][0]["counts"]))
    if d["replay"]:
        print({k:v for k,v in d["replay"].items() if k not in ("prefill","logits_npy_sha256")})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        brief(collect(name))
