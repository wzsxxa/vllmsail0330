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
    if any(x[k] != y[k] for x, y in zip(a, b, strict=True) for k in keys):
        raise ValueError(f"{task} 题目未对齐")
    before = sum(x["hit"] for x in a)
    after = sum(y["hit"] for y in b)
    return {
        "questions": count,
        "before": before,
        "after": after,
        "corrected": sum(not x["hit"] and y["hit"] for x, y in zip(a, b, strict=True)),
        "broken": sum(x["hit"] and not y["hit"] for x, y in zip(a, b, strict=True)),
        "loss": (before - after) / before if before else None,
    }


def timing(folder, decode_only=False):
    samples = defaultdict(dict)
    prompts = {}
    for r in rows(folder, "speed"):
        repeat = r["repeat"]
        if repeat == -1:
            continue
        key = r["b"], r["s"], r["n"]
        records = r["rows"]
        if (
            repeat in samples[key]
            or len(records) != r["b"]
            or r["sec"] <= 0
            or any(len(v["events"]) != r["n"] for v in records)
        ):
            raise ValueError(f"{folder} {key} 第 {repeat} 轮重复或请求不完整")
        prompts[key, repeat] = [v["prompt"] for v in records]
        samples[key][repeat] = {
            "tps": r["b"] * r["n"] / r["sec"],
            "ttft": [v["ttft"] for v in records],
            "tpot": [v["tpot"] for v in records],
        }
    expected = {(b, 128, 128) for b in (1, 4, 8)}
    if not decode_only:
        expected.update([(1, 512, 128), (1, 2048, 64), (1, 128, 512)])
    if set(samples) != expected or any(set(v) != set(range(5)) for v in samples.values()):
        raise ValueError("负载不全或正式轮次不完整")
    stats = {}
    for shape, rounds in samples.items():
        stats[shape] = {
            "tps": median(r["tps"] for r in rounds.values()),
            "ttft": median(t for r in rounds.values() for t in r["ttft"]),
            "tpot": median(t for r in rounds.values() for t in r["tpot"]),
        }
    return stats, prompts


def compare_speed(base, current, decode_only):
    original, prompts = timing(base, decode_only)
    measured, test_prompts = timing(current, decode_only)
    if prompts != test_prompts:
        raise ValueError("性能测试输入摘要不一致")
    report = []
    for shape, ref in original.items():
        result = measured[shape]
        b, s, n = shape
        report.append(
            {
                "batch": b,
                "input_tokens": s,
                "output_tokens": n,
                "bf16_tps": ref["tps"],
                "int4_tps": result["tps"],
                "gain": result["tps"] / ref["tps"] - 1,
                "bf16_ttft_ms": ref["ttft"],
                "int4_ttft_ms": result["ttft"],
                "bf16_tpot_ms": ref["tpot"],
                "int4_tpot_ms": result["tpot"],
            }
        )
    return report


def summarize(output, mode, tests):
    base = output / "bf16"
    current = output / mode
    report = {}
    for task in tests:
        if task in ("speed", "decode"):
            report[task] = compare_speed(base, current, task == "decode")
        else:
            report[task] = accuracy(base, current, task)
    print(mode, json.dumps(report, ensure_ascii=False, indent=2))
    (current / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
