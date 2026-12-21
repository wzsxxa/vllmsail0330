"""Collect long-run timings or verify the saved data without a device."""
import argparse
import hashlib
import json
from statistics import median

from collect import LOCAL, OUT

DEST = OUT / "stress"
SIZES = (1, 2, 15, 16, 17, 64, 512, 768, 783, 784, 785, 1024, 1536, 1984)
EXPECTED = {f"len{i}": i for i in SIZES} | dict(long0=None, long1=None, long5=None, repeat=1)


def collect(tag, device):
    src = LOCAL / tag
    rows = json.loads((src / "stress.json").read_text())
    for row in rows:
        raw = json.loads((src / (row["name"] + ".json")).read_text())
        assert row.items() <= raw.items()
        row.update(ids=raw["ids"], times_ms=[round(t, 6) for t in raw["times"]])
    DEST.mkdir(exist_ok=True)
    (DEST / f"{tag}.json").write_text(json.dumps(dict(tag=tag, device=device, rows=rows)) + "\n")


def check(tag):
    d = json.loads((DEST / f"{tag}.json").read_text())
    assert d["tag"] == tag
    rows = d["rows"]
    assert [r["name"] for r in rows] == list(EXPECTED)
    assert rows[0]["prompt_hash"] == rows[-1]["prompt_hash"]
    assert rows[0]["ids"] == rows[-1]["ids"]
    for row in rows:
        times = row["times_ms"]
        n = 1024 if row["name"].startswith("long") else 48
        prompt_len = EXPECTED[row["name"]]
        assert prompt_len is None or row["prompt_len"] == prompt_len
        assert n + row["prompt_len"] <= 2048
        assert n == row["n"] == len(row["ids"]) == len(times)
        assert all(t < u for t,u in zip(times, times[1:]))
        assert abs(1000*(n-1)/(times[-1]-times[0])-row["tps"]) < 1e-6
        assert hashlib.sha256(json.dumps(row["ids"]).encode()).hexdigest() == row["output_hash"]
        assert row["eos"] == next((i for i,t in enumerate(row["ids"],1) if t in (248044,248046)),None)
    longs = [r for r in rows if r["n"] == 1024]
    speed = median(r["tps"] for r in longs)
    chunks = []
    for i in range(0,1024,256):
        rates = [255000/(r["times_ms"][i+255]-r["times_ms"][i]) for r in longs]
        chunks.append(round(median(rates), 3))
    print(tag, "PPU", d["device"], f"median {speed:.4f} tok/s, per 256 tokens {chunks},",
          "first EOS in long runs", [r["eos"] for r in longs])
    return d, speed


def compare(ref, other):
    a, base = ref
    b, trial = other
    assert a["device"] == b["device"]
    pairs = list(zip(a["rows"], b["rows"], strict=True))
    assert all(x["prompt_hash"] == y["prompt_hash"] for x,y in pairs)
    same = [x["name"] for x,y in pairs if x["ids"] == y["ids"]]
    wins = sum(x["tps"] < y["tps"] for x,y in pairs if x["n"] == 1024)
    print(f'vs {a["tag"]} {100*(trial/base-1):+.3f}% long decode, {wins}/3 faster, '
          f'{len(same)}/18 identical, {sum(name.startswith("long") for name in same)}/3 identical long')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--collect-device", help="Import local runs on the given card before comparing")
    args = parser.parse_args()
    if args.collect_device is not None:
        for tag in args.tags:
            collect(tag, args.collect_device)
    ref = check(args.tags[0])
    for tag in args.tags[1:]:
        compare(ref, check(tag))
