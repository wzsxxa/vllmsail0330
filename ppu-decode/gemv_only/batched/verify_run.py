"""Check or export the general projection experiment."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import report
from gemv_adapter.shapes import PROJECTIONS


def verify(run, export):
    if not re.fullmatch(r"[a-zA-Z0-9_]+", run):
        raise ValueError("Invalid run name")
    local = ROOT / ".local"
    out = ROOT / "results" / run
    if export:
        out.mkdir(parents=True, exist_ok=True)
        for mode in ("baseline", "gemv"):
            report.export(local / f"{mode}-{run}", out, mode, batched=True)
        (out / "micro.json").write_bytes((local / "micro.json").read_bytes())
    a, b = (report.check(out, mode, batched=True) for mode in ("baseline", "gemv"))
    report.compare(a, b)
    micro = json.loads((out / "micro.json").read_text())
    assert a["device"] == b["device"] == micro["device"]
    assert micro["rows"] == [1, 2, 3, 4, 8, 16, 17, 32, 65, 127] and micro["weights"] == 8
    for name, (n, _, _, _) in PROJECTIONS.items():
        results = micro["results"][name]
        for m in micro["rows"]:
            row = results[str(m)]
            count = 8 * max(1, 16 // m) * m
            assert row["native_vs_hand"]["elements"] == count * n
            for k in ("fp64_vs_hand", "fp64_vs_native"):
                assert row[k]["elements"] == count * 32
            assert row["native_vs_hand"]["rel_l2"] < .002
        single = results["1"]
        for k, v in single["samples_us"].items():
            assert len(v) == 14 and min(v) > 0 and single["median_us"][k] == median(v)
        print(name, "single row", single["median_us"], single["native_vs_hand"],
              "max relative L2 over all row counts",
              max(r["native_vs_hand"]["rel_l2"] for r in results.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    verify(args.run, args.export)
