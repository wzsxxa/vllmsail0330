"""Verify saved measurements and reproduce the CSV index with Python 3.11+."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from statistics import median

import check_stress
import heldout
import live
import verify

ROOT = Path(__file__).resolve().parent / "results"
INDEX = ROOT.parent.parent / "runs.csv"


def baseline(tag, card, length):
    suffix = tag.split("-")[-1]
    if length == 512:
        return "baseline-" + suffix
    if length == 1024:
        return {"4": "base-long", "5": "base-reverse"}[card]
    if tag.startswith("base-"):
        return tag
    if card == "2":
        return "base-w" if suffix in ("w","a","b") else "base-n"
    if card == "3":
        if suffix == "d" and "widehead" in tag:
            return "base-t"
        return "base-" + {"m":"j","y":"z"}.get(suffix,suffix)
    if card == "4":
        return "base-" + {"f":"g","x":"r"}.get(suffix,suffix)
    if card == "5":
        return "base-p" if suffix == "p" else "base-pp"
    raise ValueError(tag)


def summary(d, rows, ref, checks):
    tag = d["tag"]
    n = rows[0]["n"]
    ref_rows = ref.get("speed",ref.get("rows"))
    ref_rows = [r for r in ref_rows if r["n"] == n]
    pairs = list(zip(rows,ref_rows,strict=True))
    assert d["device"] == ref["device"]
    assert all(a["prompt_hash"]==b["prompt_hash"] for a,b in pairs)
    speed = median(r["tps"] for r in rows)
    ref_speed = median(r["tps"] for r in ref_rows)
    is_ref = tag==ref["tag"]
    quality = d.get("replay")
    same_logits = ""
    if quality and ref.get("replay"):
        same_logits = quality["logits_npy_sha256"] == ref["replay"]["logits_npy_sha256"]
    return dict(tokens=n,device=d["device"],tag=tag,mode=d.get("mode",tag.split("-")[0]),
                ref=ref["tag"],median_tps=f"{speed:.4f}",ms_per_token=f"{1000/speed:.4f}",
                gain_pct=f"{100*(speed/ref_speed-1):.3f}",requests=len(rows),
                faster="" if is_ref else sum(a["tps"]>b["tps"] for a,b in pairs),
                identical_ids=sum(a["ids"]==b["ids"] for a,b in pairs),
                early_eos=sum(r["eos"] is not None for r in rows),
                kernels_per_step=d["trace"][0]["kernels"] if "trace" in d else "",
                top1_of_477_vs_base_d=quality["agree"] if quality else "",
                same_replay_hashes=same_logits,correct_of_16=d.get("correct",""),
                correct_of_64=checks.get(tag,""))


def build():
    rows = []
    checks = {}
    with redirect_stdout(io.StringIO()):
        for path in sorted((ROOT/"heldout").glob("*.json")):
            d = heldout.check(path.stem)
            checks[path.stem] = sum(r["correct"] for r in d["rows"])
        for n,folder,fn in [(256,ROOT,verify.load),(512,ROOT/"serve",live.verify),
                            (1024,ROOT/"stress",check_stress.check)]:
            runs = {}
            for path in sorted(folder.glob("*.json")):
                d = fn(path.stem)
                runs[path.stem] = d if n==256 else d[0]
            for tag,d in runs.items():
                ref = runs[baseline(tag,d["device"],n)]
                samples = d["speed"] if n==256 else [r for r in d["rows"] if r["n"]==n]
                rows.append(summary(d,samples,ref,checks))
    rows.sort(key=lambda r:(r["tokens"],r["device"],r["ref"],-float(r["median_tps"])))
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    print("Verified speed runs",dict(Counter(r["tokens"] for r in rows)),
          "held-out runs",len(checks),"requests",sum(r["requests"] for r in rows),
          "early EOS",sum(r["early_eos"] for r in rows))
    return out.getvalue()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="Regenerate the index after collecting local data")
    args = parser.parse_args()
    data = build()
    if args.write:
        INDEX.write_text(data)
    elif data != INDEX.read_text():
        raise SystemExit("Index differs from the JSON data")
