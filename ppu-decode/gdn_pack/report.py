"""Export local measurements or verify the compact results without a PPU."""
import argparse
import gzip
import json
from pathlib import Path
import re
from statistics import mean
import sys

import gsm8k

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "round2"))
import collect
import verify


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def export(tag):
    src = collect.LOCAL / tag
    log = (src / "server.log").read_text()
    assert "Using AttentionBackendEnum.FLASH_ATTN backend." in log
    assert "Using FlashAttention version 3" in log
    assert ("Packed 48 GDN projections" in log) == tag.startswith("pack-")
    collect.collect(tag)
    rows = read_rows(src / "gsm8k.jsonl")
    assert len(rows) == 100
    with (collect.OUT / f"{tag}.gsm8k.jsonl").open("w") as out:
        for row, (i, _, gold) in zip(rows, gsm8k.dataset(), strict=True):
            assert i == row["id"] and row["gold"] == gold
            assert gsm8k.extract(row.pop("text")) == row["prediction"]
            print(json.dumps(row), file=out)


def projection_us(tag):
    """Identify just the two input GEMVs by the observed ZW810E launch grids."""
    with gzip.open(verify.ROOT / f"{tag}.trace.json.gz") as f:
        events = json.load(f)["traceEvents"]
    starts = sorted(e["ts"] for e in events if e["cat"] == "gpu_user_annotation")
    kernels = sorted((e for e in events if e["cat"] == "kernel" and collect.pick(e["name"]) == "gemv"),
                     key=lambda e: e["ts"])
    pattern = [8240] if tag.startswith("pack-") else [8192, 96]
    per_step = []
    for start, end in zip(starts, starts[1:] + [float("inf")]):
        projections = [k for k in kernels if start - .01 <= k["ts"] < end - .01
                       and k["args"]["grid"][0] in (8192, 96, 8240)]
        assert [k["args"]["grid"][0] for k in projections] == pattern * 48
        per_step.append(sum(k["dur"] for k in projections))
    return mean(per_step)


def check(tag):
    d = verify.load(tag)
    for step in d["trace"]:
        counts = step["counts"]
        assert counts["flash"] == 32 and not counts.get("unified")
        assert counts["gemv"] == (257 if tag.startswith("pack-") else 305)
    assert d["replay"]["n"] == 477
    collect.brief(d)
    print("Mean GDN input projection us/step", round(projection_us(tag), 3))
    rows = read_rows(verify.ROOT / f"{tag}.gsm8k.jsonl")
    assert len(rows) == 100
    for i, row in enumerate(rows, 1):
        assert row["id"] == i
        assert row["correct"] == gsm8k.matches(row["prediction"], row["gold"])
        assert row["finish"] in ("stop", "length") and 0 < row["tokens"] <= gsm8k.LIMIT
    print("GSM8K", sum(r["correct"] for r in rows), "/ 100",
          "unparsed", [r["id"] for r in rows if r["prediction"] is None],
          "truncated", [r["id"] for r in rows if r["finish"] == "length"])
    return d, rows


def report(run, publish):
    if not re.fullmatch("[a-zA-Z0-9_]+", run):
        raise ValueError("Invalid run name")
    collect.LOCAL = ROOT / ".local"
    collect.OUT = verify.ROOT = ROOT / "results" / run
    tags = ["baseline-" + run, "pack-" + run]
    if publish:
        collect.OUT.mkdir(parents=True, exist_ok=True)
        for tag in tags:
            export(tag)
        (collect.OUT / "micro.json").write_bytes((collect.LOCAL / "micro-result.json").read_bytes())
    (a, baseline), (b, pack) = map(check, tags)
    verify.compare(a, b)
    micro = json.loads((verify.ROOT / "micro.json").read_text())
    assert micro["device"] == a["device"]
    for key, width in (("qkvz", 16384), ("ba", 96)):
        row = micro[key]
        assert row["elements"] == 128 * width and not row["nonfinite_pairs"]
        print(key, row["different"], "/", row["elements"], "different, max abs", row["max_abs"])
    changes = {"both wrong": [], "lost": [], "gained": [], "different predictions": []}
    for x, y in zip(baseline, pack, strict=True):
        assert x["prompt_sha256"] == y["prompt_sha256"] and x["gold"] == y["gold"]
        if x["prediction"] != y["prediction"]:
            changes["different predictions"].append(x["id"])
        if not x["correct"] or not y["correct"]:
            group = "lost" if x["correct"] else "gained" if y["correct"] else "both wrong"
            changes[group].append(x["id"])
    print(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--export", action="store_true", help="read local raw files first")
    args = parser.parse_args()
    report(args.run, args.export)
