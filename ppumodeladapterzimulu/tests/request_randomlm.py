"""Send concurrent requests to the running vLLM completions endpoint."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def request_one(i):
    url = f"http://127.0.0.1:{os.getenv('PORT', '8000')}/v1/completions"
    payload = dict(model="randomlm", prompt=f"Request {i}: Hello world",
                   max_tokens=32, ignore_eos=True, temperature=0.8, seed=42 + i)
    req = Request(url, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if result["usage"]["completion_tokens"] != 32 or choice["finish_reason"] != "length":
        raise RuntimeError(result)
    return i, result["id"], result["usage"], choice["text"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=8)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=min(16, args.requests)) as pool:
        for item in pool.map(request_one, range(args.requests)):
            print(item)
