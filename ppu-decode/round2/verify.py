"""Recalculate published timing and kernel counts offline, using Python 3.11+."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

from collect import pick
from prompts import SHORT

ROOT = Path(__file__).resolve().parent / "results"


def load(tag):
    d = json.loads((ROOT/f"{tag}.json").read_text())
    assert d["tag"] == tag and len(d["speed"]) == 8
    for row in d["speed"]:
        assert row["n"] == len(row["ids"]) == 256
        assert row["output_hash"] == hashlib.sha256(json.dumps(row["ids"]).encode()).hexdigest()
        assert abs(255000/row["elapsed_ms"]-row["tps"]) < 1e-8
        assert row["eos"] == next((i for i,t in enumerate(row["ids"],1) if t in (248044,248046)),None)
    assert d["median_tps"] == median(r["tps"] for r in d["speed"])
    for row, (_,expected) in zip(d["checks"], SHORT, strict=True):
        assert row["correct"] == (row["answer"] == expected)
    assert d["correct"] == sum(r["correct"] for r in d["checks"])
    with gzip.open(ROOT/f"{tag}.trace.json.gz") as f:
        events = json.load(f)["traceEvents"]
    steps = sorted(e["ts"] for e in events if e["cat"] == "gpu_user_annotation")
    assert len(steps) == 4
    for start,end,r in zip(steps,steps[1:]+[float("inf")],d["trace"],strict=True):
        ops = [e for e in events if e["cat"]=="kernel" and start-.01 <= e["ts"] < end-.01]
        assert len(ops)==r["kernels"]==sum(r["counts"].values())
        assert r["counts"]["gdn"] == 48
        for k,v in r["counts"].items():
            durations = [e["dur"] for e in ops if pick(e["name"])==k]
            assert len(durations)==v and abs(sum(durations)-r["us"][k]) < 1e-5
        if tag.startswith("lean"):
            assert r["counts"]["conv_clear"] == 48 and r["counts"]["arange"] == 1
        mode = tag.split("-")[0]
        if "pack" in mode:
            # Count one fused SwiGLU per replaced gate projection.
            assert sum(r["counts"].get(name,0) for name in ("gemv","mv","tile_mv","stride","swiglu")) == 257
        if "norm" in mode:
            assert r["counts"]["residual_rms"] == 128 and r["counts"]["gate_rms"] == 48
        if "post" in mode:
            assert r["counts"]["residual_rms"] == 64
        if "paired" in mode:
            assert r["counts"]["residual_rms"] == 128
        if "regate" in mode:
            assert r["counts"]["gate_rms"] == 48
        if "view" in mode:
            assert "pack_copy" not in r["counts"]
        if "glu" in mode:
            assert r["counts"]["tile_mv" if "dual" in mode else "swiglu"] == 64
        if "mv" in mode:
            expected = 144 if "glu" in mode else 208
            expected += 48 if "wide" in mode else 0
            expected += 1 if "head" in mode else 0
            if "tile" in mode:
                down = 64 if "order" in mode else 0
                tiled = 64 if "down" in mode else 128
                assert r["counts"].get("stride",0) == down
                assert r["counts"].get("tile_mv",0) == tiled-down
                expected -= tiled
            assert r["counts"]["mv"] == expected
    return d


def compare(a,b):
    assert a["device"] == b["device"]
    rows = list(zip(a["speed"],b["speed"],strict=True))
    assert all(x["prompt_hash"] == y["prompt_hash"] for x,y in rows)
    identical = sum(x["ids"]==y["ids"] for x,y in rows)
    wins = sum(y["tps"]>x["tps"] for x,y in rows)
    gain = 100*(b["median_tps"]/a["median_tps"]-1)
    pairs = [100*(y["tps"]/x["tps"]-1) for x,y in rows]
    same_logits = "-"
    if a["replay"] and b["replay"]:
        same_logits = str(a["replay"]["logits_npy_sha256"]==b["replay"]["logits_npy_sha256"])
    print(f'{a["tag"]} vs {b["tag"]} {gain:+.3f}%, wins {wins}/8, '
          f'paired {min(pairs):+.3f}..{max(pairs):+.3f}%, same IDs {identical}/8, '
          f'same short answers {a["checks"]==b["checks"]}, same saved logits {same_logits}')


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in ROOT.glob("*.json"))
    runs = [load(tag) for tag in names]
    for d in runs:
        q = d["replay"]
        print(f'{d["tag"]:17s} PPU {d["device"]}: {d["median_tps"]:.4f} tok/s, '
              f'{d["trace"][0]["kernels"]} kernels, {d["correct"]}/16, '
              f'early EOS {sum(bool(p["eos"]) for p in d["speed"])}, '
              f'replay vs base-d {q["agree"] if q else "-"}/477')
    if len(sys.argv)>2:
        for trial in runs[1:]:
            compare(runs[0],trial)
