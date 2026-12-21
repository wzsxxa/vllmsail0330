"""Independent exact-answer smoke tests with generated ground truth."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "heldout"


def cases():
    for i in range(8):
        a,b,c = 128+i*27, 37-i*3, 129+19*i
        yield "arithmetic", f"计算 {a} 乘 {b} 再减 {c}，只输出十进制整数。", str(a*b-c)
        total, remain = (12+i)*19+7, 7+2*i
        yield "arithmetic", (f"A store has {total} apples and reserves {remain} for a display. "
                             f"How many complete boxes of {i+5} apples can it fill with the rest? "
                             "Reply with just the integer."), str((total-remain)//(i+5))
    for i in range(8):
        nums = [(i*13+j*7+3)%23 for j in range(8)]
        yield "python", (f"In Python 3 what is sum(v for v in {nums} if v % 3 == {i%3})? "
                         "Reply only with the integer."), str(sum(v for v in nums if v%3==i%3))
        text = "honeydewstrawberry"
        start,end,step = i, i+8, 2+i%2
        yield "python", (f'Python 表达式 "{text}"[{start}:{end}:{step}] 的结果是什么？'
                         '只返回结果字符串，不加引号。'), text[start:end:step]
    for i in range(8):
        nums = [(11*j+17*i+4)%53 for j in range(7)]
        yield "format", (f"请将 {nums} 降序排列。只输出英文逗号分隔的数字，"
                         "不加空格和括号。"), ",".join(map(str,sorted(nums,reverse=True)))
        sku = f"JQ-{i*183+23:04d}"
        payload = json.dumps([{"sku":"H98", "units":12},{"sku":sku,"units":100+i},
                              {"sku":"R05","units":90-i}])
        yield "format", (f"Given the inventory {payload}, which sku has the most units? "
                         "Output only that sku, without quotes."), sku
    for i,n in enumerate((48,84,120,148)):
        records = [(f"ID{100+j}",f"K{(j*3931+173*i+1)%9973:04d}") for j in range(n)]
        table = "\n".join(f"{key} {code}" for key,code in records)
        for j in (0,n//3,2*n//3,n-1):
            key,code = records[j]
            yield "retrieval", (f"下表每行有一个编号和一个代号。\n{table}\n"
                                f"请查找编号 {key} 的代号，仅返回代号本身。"), code


def run(tag):
    # Keep the client out of the standard-library verification path.
    from client import chat_ids, post, sha
    rows = []
    for category, prompt, expected in cases():
        ids = chat_ids(prompt)
        assert len(ids)+24 <= 2048
        with post("/v1/completions", prompt=ids, max_tokens=24, temperature=0) as f:
            choice = json.load(f)["choices"][0]
        answer = choice["text"].strip()
        rows.append(dict(category=category, prompt_hash=sha(ids), prompt_len=len(ids),
                         text_sha256=sha256(prompt.encode()).hexdigest(),
                         expected=expected, answer=answer, correct=answer==expected,
                         finish_reason=choice["finish_reason"]))
    OUT.mkdir(exist_ok=True)
    data = dict(tag=tag, device=os.environ.get("CUDA_VISIBLE_DEVICES","3"), rows=rows)
    with (OUT/f"{tag}.json").open("x") as out:
        out.write(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def check(tag):
    d = json.loads((OUT/f"{tag}.json").read_text())
    assert tag == d["tag"] and len(d["rows"]) == 64
    hits, total = Counter(), Counter()
    for row, (group,prompt,target) in zip(d["rows"], cases(), strict=True):
        assert group == row["category"] and target == row["expected"]
        assert row["text_sha256"] == sha256(prompt.encode()).hexdigest()
        assert row["correct"] == (row["answer"] == target)
        hits[group] += int(row["correct"])
        total[group] += 1
    print(tag, str(sum(hits.values()))+"/64",
          ", ".join(f"{g} {hits[g]}/{total[g]}" for g in total),
          "max input",max(r["prompt_len"] for r in d["rows"]),
          "truncated",sum(r["finish_reason"]=="length" for r in d["rows"]))
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        assert len(args.tags)==1
        run(args.tags[0])
    base = check(args.tags[0])
    for tag in args.tags[1:]:
        trial = check(tag)
        pairs = list(zip(base["rows"],trial["rows"],strict=True))
        assert all(a["prompt_hash"]==b["prompt_hash"] for a,b in pairs)
        print("changed answers",sum(a["answer"]!=b["answer"] for a,b in pairs),
              "lost",[i for i,(a,b) in enumerate(pairs) if a["correct"] and not b["correct"]],
              "gained",[i for i,(a,b) in enumerate(pairs) if b["correct"] and not a["correct"]])
