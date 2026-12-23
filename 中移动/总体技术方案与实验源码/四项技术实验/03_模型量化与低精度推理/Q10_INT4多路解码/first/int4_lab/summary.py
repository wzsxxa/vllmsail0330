"""按本次运行的同卡 BF16 对照汇总完整评分和各档吞吐。"""

import json
from collections import defaultdict
from statistics import median


def rows(folder, task):
    with (folder / (task + ".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def accuracy(base, candidate, task):
    a, b = rows(base, task), rows(candidate, task)
    count = 1346 if task == "ceval" else 1319
    if len(a) != count or len(b) != count:
        raise ValueError(f"{task} 评分不完整")
    keys = ("subject", "id", "prompt", "gold") if task == "ceval" else ("i", "prompt", "gold")
    if any(x[k] != y[k] for x, y in zip(a, b) for k in keys):
        raise ValueError(f"{task} 题目未对齐")
    before = sum(x["hit"] for x in a)
    after = sum(y["hit"] for y in b)
    return {
        "questions": count,
        "before": before,
        "after": after,
        "corrected": sum(not x["hit"] and y["hit"] for x, y in zip(a, b)),
        "broken": sum(x["hit"] and not y["hit"] for x, y in zip(a, b)),
        "loss": (before - after) / before if before else None,
    }


def timing(folder, decode_only=False):
    times = defaultdict(list)
    for r in rows(folder, "speed"):
        if r["repeat"] >= 0:
            key = r["b"], r["s"], r["n"]
            times[key].append(r["b"] * r["n"] / r["sec"])
    expected = {(b, 128, 128) for b in (1, 4, 8)}
    if not decode_only:
        expected.update([(1, 512, 128), (1, 2048, 64), (1, 128, 512)])
    if set(times) != expected or any(len(v) != 5 for v in times.values()):
        raise ValueError("负载不全或正式轮次不是五轮")
    return {shape: median(values) for shape, values in times.items()}


def summarize(output, mode, tests):
    base = output / "bf16"
    current = output / mode
    report = {}
    for task in tests:
        if task in ("speed", "decode"):
            original = timing(base, task == "decode")
            measured = timing(current, task == "decode")
            report[task] = [
                dict(
                    batch=b,
                    input_tokens=s,
                    output_tokens=n,
                    bf16_tps=tps,
                    int4_tps=measured[b, s, n],
                    gain=measured[b, s, n] / tps - 1,
                )
                for (b, s, n), tps in original.items()
            ]
        else:
            report[task] = accuracy(base, current, task)
    print(mode, json.dumps(report, ensure_ascii=False, indent=2))
    (current / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
