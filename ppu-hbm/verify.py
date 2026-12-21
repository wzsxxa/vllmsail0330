"""Recompute the rates from recorded device-event intervals. Standard library only."""
from collections import Counter
from pathlib import Path
import json
import math
import sys
from statistics import median

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
GIB = 1 << 30


def rate(nbytes, ms, recorded):
    assert ms and all(math.isfinite(x) and x > 0 for x in ms)
    bw = nbytes/1e6/median(ms)
    assert math.isclose(bw, recorded, rel_tol=1e-10), (bw, recorded)
    return bw


def check_file(path):
    d = json.loads(path.read_text())
    card = d["meta"]["before"]
    assert card["name"] == "PPU-ZW810E"
    assert int(card["memory.used"]) <= 256 and int(card["utilization.ppu"]) == 0
    test = path.stem.split("-")[0]
    if test == "scan":
        assert len(d["samples"]) == 41
        for row in d["samples"]:
            rate(d["nbytes"], row["ms"], row["gb_s"])
        return
    if test == "sustained":
        assert len(d["interval_ms"]) == 64 and len(d["snapshots"]) == 63
        assert math.isclose(sum(d["interval_ms"]), d["total_ms"], rel_tol=1e-5)
        assert abs(d["wall_s"] - d["total_ms"]/1e3) < 0.25
        a = d["disasm"]
        assert a["isa"].count("vmem.ld.b32x4.") == a["loads_16B_per_lane"]
        assert "vmem.st" not in a["isa"]
        assert a["loads_16B_per_lane"]*16*a["warp_size"]*d["warps"] == d["block"]*2
        total = d["bytes_per_graph"]*d["graphs_per_interval"]*len(d["interval_ms"])
        bw = rate(total, [d["total_ms"]], d["gb_s"])
        print(f"continuous    {bw:.2f} GB/s   {100*bw/2765:.2f}%")
        return
    cases = d["cases"]
    if test == "rotating":
        assert len(cases) == 16
        for r in cases:
            factor = 2 if r["mode"] == "copy" else 1
            rate(r["input_MiB"] * (1 << 20) * factor, r["times_ms"], r["median_gb_s"])
    elif test in ("direct", "extended", "deep", "steady", "wide"):
        for row in cases:
            assert len(row["times_ms"]) == 14
            if test in ("direct", "extended", "deep"):
                a = row["disasm"]
                assert a["isa"].count("vmem.ld.b32x4.") == a["loads_16B_per_lane"]
                assert "vmem.st" not in a["isa"]
                assert 16*a["loads_16B_per_lane"]*a["warp_size"]*row["warps"] == row["block"]*2
                key = f'{row["block"]}x{row["warps"]}'
                size = d["bytes_per_graph"]
            else:
                key = row["mode"]
                size = (48 if test == "wide" else 16)*GIB
                if key == "copy":
                    assert row["output_bytes"] == size
                    size *= 2
                else:
                    b, _, c, _ = d["configs"][key]
                    element = 4 if key.startswith("xor") else 2
                    assert row["output_bytes"] == 4*size//(b*c*element)
                assert size == row["traffic_bytes"]
            bw = rate(size, row["times_ms"][4:], row["steady_gb_s"])
            print(f"{path.stem:14} {key:10} {bw:8.2f} GB/s  {100*bw/2765:6.2f}%")
    elif test == "model":
        assert sum(d["counts"].values()) == 305
        total = sum(2*math.prod(d["shapes"][k])*count for k, count in d["counts"].items())
        assert total == d["weight_bytes"] == 51_243_909_120
        for mode in (("load_only" if len(d["read_spec"]) == 2 else "sum"), "gemv"):
            block = [r for r in cases if r["mode"] == mode]
            values = [rate(total, r["times_ms"], r["median_gb_s"]) for r in block]
            assert len(values) == 8
            print(f"{path.stem:14} {mode:10} {median(values):8.2f} GB/s")
    elif test in ("footprint", "large", "partition"):
        total = d["bytes_per_graph"] if test == "footprint" else d["total_bytes"]
        if test == "large":
            counts = Counter((r["mode"], tuple(r["spec"])) for r in cases)
            assert len(counts) == 110 and set(counts.values()) == {2}
        for r in cases:
            rate(total, r["times_ms"], r["median_gb_s"])
    else:
        raise ValueError(path.name)


if __name__ == "__main__":
    paths = sorted(ROOT.glob("*.json"))
    if not paths:
        raise RuntimeError("No results")
    for path in paths:
        check_file(path)
    print(f"Verified {len(paths)} result files.")
