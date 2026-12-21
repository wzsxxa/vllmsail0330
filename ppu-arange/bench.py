"""Serial loopback SSE runs. Run only against the dedicated worker in serve.sh."""
import json
import os
import sys
import hashlib
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODE = sys.argv[1]
LOCAL = ROOT / ".local" / MODE
URL = f"http://127.0.0.1:{os.getenv('PORT','18528')}/v1/completions"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def run(name, start=0, count=4, length=256, offset=1000):
    if start:
        control = LOCAL / "arm.json"
        if control.exists():
            raise RuntimeError("Stale arm.json: check worker before continuing")
        folder = LOCAL / name
        folder.mkdir(exist_ok=False)
        control.write_text(json.dumps(dict(name=name, start=start, count=count)))
    payload = dict(model="window-demo", prompt=list(range(offset, offset+24)),
                   stream=True, stream_interval=1, return_token_ids=True,
                   max_tokens=length, temperature=0, ignore_eos=True)
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    arrivals = []
    tokens = []
    t0 = time.perf_counter()
    with opener.open(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            now = time.perf_counter()
            event = json.loads(line[6:])
            for choice in event["choices"]:
                ids = choice.get("token_ids") or []
                if ids:
                    if len(ids) != 1:
                        raise ValueError("SSE chunk contained multiple tokens")
                    tokens.extend(ids)
                    arrivals.append((now-t0)*1000)
    if len(arrivals) != length:
        raise ValueError(f"{name}: got {len(arrivals)} token timestamps")
    if start and (control.exists() or len(list(folder.glob("*.gz"))) != 2):
        raise RuntimeError("Missing trace: check custom worker and server log")
    ms = (arrivals[-1]-arrivals[0])/(length-1)
    row = dict(name=name, tokens=length, ttft_ms=arrivals[0], tpot_ms=ms,
               decode_tps=1000/ms, token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
               arrivals_ms=arrivals)
    print(name, round(ms, 3), 'ms', round(1000/ms, 2), 'tok/s', flush=True)
    (LOCAL / f"{name}.json").write_text(json.dumps(row))
    return row


if __name__ == "__main__":
    if MODE not in ("base", "cached"):
        raise ValueError(MODE)
    if (LOCAL/"early").exists():
        raise RuntimeError("Archive the previous run first")
    run("warmup", length=32)
    for i in range(5):
        run(f"run{i}", offset=1000 + 100*i)
    run("early", 1)
    run("middle", 128)
