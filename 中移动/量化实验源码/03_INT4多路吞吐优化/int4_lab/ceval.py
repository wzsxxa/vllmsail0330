"""One-letter answer, zero shot, greedy; no use of test split or gold in prompt."""

import concurrent.futures
import json
import os
import re
from pathlib import Path


def evaluate(dest, ids, post, sha):
    rows = json.loads((Path(os.environ["Z"]) / "ceval" / "val.json").read_text())

    def one(r):
        p = (
            "请解答以下中文单项选择题。只输出正确选项的字母（A、B、C 或 D），不需要解释。\n"
            + r["question"]
            + "\n"
            + "\n".join(k + ". " + r[k] for k in "ABCD")
            + "\n答案："
        )
        toks = ids(p)
        with post(
            "/v1/completions", prompt=toks, temperature=0, max_tokens=8, return_token_ids=True
        ) as res:
            reply = json.load(res)["choices"][0]
        s = reply["text"].strip()
        pred = s if re.fullmatch("[ABCD]", s) else None
        return {
            "subject": r["subject"],
            "id": r["id"],
            "gold": r["answer"],
            "pred": pred,
            "hit": pred == r["answer"],
            "prompt": sha(toks),
            "n": len(toks),
            "output": sha(reply["token_ids"]),
        }

    a = 0
    with (
        (dest / "ceval.jsonl").open("x", buffering=1) as f,
        concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool,
    ):
        for i, row in enumerate(pool.map(one, rows), 1):
            print(json.dumps(row), file=f)
            a += row["hit"]
            if i % 200 == 0 or i == len(rows):
                print("CEval", i, a, flush=True)
