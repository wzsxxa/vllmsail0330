"""Fixed work and natural-stop scoring for a local vLLM instance."""

import concurrent.futures
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from decimal import Decimal
from pathlib import Path
from time import perf_counter as now

tag = os.environ["RUN"]
dest = Path(os.environ["OUTDIR"])
url = "http://127.0.0.1:" + os.environ["PORT"]


def sha(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def post(path, **kw):
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url + path,
        json.dumps(dict(model="zq16", **kw)).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        return op.open(req, timeout=600)
    except urllib.error.HTTPError as e:
        print(e.read()[:1000])
        raise


def ids(s):
    with post(
        "/tokenize",
        messages=[{"role": "user", "content": s}],
        add_generation_prompt=True,
        chat_template_kwargs={"enable_thinking": False},
    ) as r:
        return json.load(r)["tokens"]


def stream(prompt, n):
    ts = []
    out = []
    start = now()
    with post(
        "/v1/completions",
        prompt=prompt,
        stream=True,
        stream_interval=1,
        return_token_ids=True,
        max_tokens=n,
        temperature=0,
        ignore_eos=True,
    ) as r:
        for line in r:
            t = now()
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            for c in json.loads(line[6:])["choices"]:
                new = c.get("token_ids") or []
                if new:
                    out.extend(new)
                    ts.extend([(t - start) * 1e3] * len(new))
    end = now()
    assert len(ts) == n
    return {
        "prompt": sha(prompt),
        "answer": sha(out),
        "ttft": ts[0],
        "tpot": (ts[-1] - ts[0]) / (n - 1),
        "e2e": 1e3 * (end - start),
        "events": [round(t, 3) for t in ts],
    }


def speed(decode_only=False):
    tests = [
        (1, 128, 128),
        (1, 512, 128),
        (1, 2048, 64),
        (4, 128, 128),
        (8, 128, 128),
        (1, 128, 512),
    ]
    if decode_only:
        tests = [(b, 128, 128) for b in (1, 4, 8)]
    with (
        (dest / "speed.jsonl").open("x", buffering=1) as f,
        concurrent.futures.ThreadPoolExecutor(16) as pool,
    ):
        for b, s, n in tests:
            for repeat in range(-1, 5):
                prompts = [
                    [1000 + i * 3000 + max(repeat, 0) * 79 + j for j in range(s)] for i in range(b)
                ]
                start = now()
                rows = list(pool.map(lambda p, n=n: stream(p, n), prompts))
                sec = now() - start
                v = {
                    "b": b,
                    "s": s,
                    "n": n,
                    "repeat": repeat,
                    "sec": sec,
                    "tps": b * n / sec,
                    "rows": rows,
                }
                print(tag, b, s, n, repeat, round(v["tps"], 3))
                print(json.dumps(v), file=f)


def extract(s):
    m = re.fullmatch(
        r"####\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", s.strip().split("\n")[-1].strip()
    )
    return str(Decimal(m[1].replace(",", ""))) if m else None


def gsm():
    ds = Path(os.environ["GSM"]).read_bytes()
    assert (
        hashlib.sha256(ds).hexdigest()
        == "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
    )

    def one(pair):
        i, x = pair
        item = json.loads(x)
        gold = extract(item["answer"])
        assert gold
        prompt = ids(
            item["question"]
            + "\n\nSolve this step by step. Keep the calculation brief. On the last line write #### followed by the numeric answer only, without units."
        )
        with post(
            "/v1/completions",
            prompt=prompt,
            temperature=0,
            max_tokens=768,
            ignore_eos=False,
            return_token_ids=True,
        ) as r:
            resp = json.load(r)["choices"][0]
        pred = extract(resp["text"])
        return {
            "i": i,
            "prompt": sha(prompt),
            "answer": sha(resp["token_ids"]),
            "n": len(resp["token_ids"]),
            "gold": gold,
            "pred": pred,
            "hit": pred is not None and Decimal(pred) == Decimal(gold),
            "stop": resp["finish_reason"],
        }

    with (
        (dest / "gsm.jsonl").open("x", buffering=1) as f,
        concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool,
    ):
        acc = 0
        for row in pool.map(one, enumerate(ds.splitlines(), 1)):
            print(json.dumps(row), file=f)
            acc += row["hit"]
            if row["i"] % 50 == 0:
                print(tag, row["i"], acc)
        print(tag, "gsm", row["i"], acc)


if __name__ == "__main__":
    from . import capture, ceval

    for task in sys.argv[1:]:
        if task == "ceval":
            ceval.evaluate(dest, ids, post, sha)
        elif task == "gsm":
            gsm()
        elif task in ("speed", "decode"):
            speed(decode_only=task == "decode")
        elif task == "capture":
            capture.run(ids, post)
        else:
            raise ValueError(task)
