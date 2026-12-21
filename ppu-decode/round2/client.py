"""Run serial requests with single-token SSE chunks. This process owns no PPU."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

from prompts import LONG, SHORT

TAG = sys.argv[1]
ROOT = Path(__file__).resolve().parent
DEST = ROOT / ".local" / TAG
BASE = f"http://127.0.0.1:{os.getenv('PORT','18603')}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, **payload):
    req = urllib.request.Request(BASE + path, json.dumps(dict(model="window-demo", **payload)).encode(),
                                 {"Content-Type": "application/json"})
    try:
        return OPENER.open(req, timeout=300)
    except urllib.error.HTTPError as e:
        print(e.read().decode()[:1000])
        raise


def chat_ids(prompt):
    data = dict(messages=[dict(role="user", content=prompt)],
                add_generation_prompt=True, chat_template_kwargs={"enable_thinking": False})
    with post("/tokenize", **data) as f:
        return json.load(f)["tokens"]


def sha(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def run(name, ids, n=256):
    times, tokens = [], []
    start = time.perf_counter()
    with post("/v1/completions", prompt=ids, stream=True, stream_interval=1, return_token_ids=True,
              max_tokens=n, temperature=0, ignore_eos=True) as f:
        for line in f:
            now = time.perf_counter()
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            for choice in json.loads(line[6:])["choices"]:
                chunk = choice.get("token_ids") or []
                if chunk:
                    assert len(chunk) == 1
                    tokens.extend(chunk)
                    times.append((now-start)*1000)
    assert len(tokens) == n
    ms = (times[-1]-times[0])/(n-1)
    print(TAG, name, round(1000/ms, 3), "tok/s", flush=True)
    info = dict(name=name, prompt_len=len(ids), prompt_hash=sha(ids), n=n, output_hash=sha(tokens),
                eos=next((i for i,t in enumerate(tokens, 1) if t in (248044,248046)), None),
                tpot_ms=ms, tps=1000/ms, ttft_ms=times[0])
    (DEST / (name+".json")).write_text(json.dumps(dict(info, ids=tokens, times=times)))
    return info


def test_short(prompt, expected):
    ids = chat_ids(prompt)
    with post("/v1/completions", prompt=ids, max_tokens=24, temperature=0) as f:
        response = json.load(f)["choices"][0]["text"].strip()
    return dict(prompt_hash=sha(ids), answer=response, correct=response == expected)


def profile(ids):
    (DEST / "sample").mkdir()
    (DEST / "arm.json").write_text(json.dumps(dict(name="sample", start=128, count=4)))
    run("profile", ids, 140)
    if len(list((DEST / "sample").glob("*.gz"))) != 2:
        raise RuntimeError("Missing trace")


def main():
    prompts = [chat_ids(p) for p in LONG]
    (DEST / "prompts.json").write_text(json.dumps(prompts))
    run("warmup", prompts[0], 64)
    results = [run(f"p{i}", ids) for i, ids in enumerate(prompts)]
    scores = [test_short(*pair) for pair in SHORT]
    print(TAG, "score", sum(s["correct"] for s in scores), "/", len(scores), flush=True)
    stats = dict(tag=TAG, device=os.environ.get("CUDA_VISIBLE_DEVICES","3"),
                 speed=results, checks=scores)
    (DEST / "results.json").write_text(json.dumps(stats, indent=2))
    profile(prompts[0])
    if os.getenv("REPLAY"):
        from replay import replay
        replay(post, DEST, DEST.parent / os.environ["REPLAY"], prompts, DEST.parent / "base-a")


if __name__ == "__main__":
    main()
