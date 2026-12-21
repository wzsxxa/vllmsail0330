"""End-to-end measurements through launch.sh. No teacher forcing or profiling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "serve"

PROMPTS = [
    "用中文写一篇至少一千字的文章，给新入职的同事解释如何设计一套图书馆借阅系统，覆盖并发借阅、预约、归还和测试。",
    "Write at least 850 words teaching a new engineering team to build a local file index. Include pseudocode for updates, failure recovery, and a test plan.",
    "请写一份至少一千字的博物馆讲解词，展示机械钟的组成、擒纵机构和摆长对走时的影响，加上两组课堂互动。",
    "Write a detailed tutorial of at least 800 words on comparing sorting algorithms. Include runnable Python benchmarks, input families and ways of interpreting results.",
    "给新手写一篇至少一千字的园艺入门指南，比较阳台种薄荷、罗勒和番茄的光照、水分和温度需求，再列一个月的观察计划。",
    "Write an original story of at least 900 words, in English, about a boat builder who finds a lost painting under a floorboard. Include dialogue and a surprising ending.",
    "请用 Python 实现完整的有向图拓扑排序和环检测，写出单元测试和命令行入口，再用不少于一千字说明如何处理各种边界情况。",
    "Develop an 850-word lesson plan teaching high school students about feedback loops. Include examples, an interactive experiment, questions and worked solutions.",
]


def run(tag):
    from client import DEST, chat_ids, run as request
    prompts = [chat_ids(p) for p in PROMPTS]
    request("warmup", prompts[0], 64)
    rows = []
    for i,ids in enumerate(prompts):
        name = f"extra{i}"
        request(name, ids, 512)
        row = json.loads((DEST / f"{name}.json").read_text())
        row["prompt_ids"] = ids
        row["times"] = [round(v,6) for v in row["times"]]
        rows.append(row)
    # launch.sh prints the selected implementation before exec.
    first = (DEST/"server.log").open().readline()
    alias = tag.split("-")[0]
    if not first.startswith(alias+" ("):
        raise ValueError("Unexpected launch.sh header")
    mode = first.split("(",1)[1].split(")",1)[0]
    d = dict(tag=tag, device=os.environ["CUDA_VISIBLE_DEVICES"], mode=mode, rows=rows)
    OUT.mkdir(exist_ok=True)
    with (OUT/f"{tag}.json").open("x") as out:
        out.write(json.dumps(d)+"\n")


def verify(tag):
    d = json.loads((OUT/f"{tag}.json").read_text())
    assert d["tag"] == tag and len(d["rows"]) == len(PROMPTS)
    early = []
    for i,r in enumerate(d["rows"]):
        assert r["name"] == f"extra{i}"
        assert len(r["prompt_ids"]) == r["prompt_len"]
        for ids,key in [(r["prompt_ids"],"prompt_hash"),(r["ids"],"output_hash")]:
            assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == r[key]
        t = r["times"]
        assert r["n"] == len(t) == len(r["ids"]) == 512
        assert all(v > u for u,v in zip(t,t[1:]))
        assert abs(r["tps"]-511000/(t[-1]-t[0])) < 1e-6
        assert r["eos"] == next((j for j,v in enumerate(r["ids"],1) if v in (248044,248046)),None)
        if r["eos"] is not None:
            early.append((i,r["eos"]))
    speed = median(r["tps"] for r in d["rows"])
    print(tag, d["mode"], "PPU", d["device"], f"{speed:.4f} tok/s, {1000/speed:.4f} ms/token,",
          "EOS",early)
    return d, speed


def compare(ref, trial):
    a,x = ref
    b,y = trial
    assert a["device"] == b["device"]
    rows = list(zip(a["rows"],b["rows"],strict=True))
    assert all(m["prompt_ids"]==n["prompt_ids"] for m,n in rows)
    gains = [100*(n["tps"]/m["tps"]-1) for m,n in rows]
    print(f'vs {a["tag"]} {100*(y/x-1):+.3f}% ({min(gains):+.3f}..{max(gains):+.3f}% paired), '
          f'{sum(g>0 for g in gains)}/8 faster, {sum(m["ids"]==n["ids"] for m,n in rows)}/8 identical')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    if args.run:
        assert len(args.tags)==1
        run(args.tags[0])
    ref = verify(args.tags[0])
    for tag in args.tags[1:]:
        compare(ref, verify(tag))
