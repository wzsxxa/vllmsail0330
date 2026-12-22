"""给本机已启动的服务发送一次文本续写请求，客户端只使用 Python 标准库。"""

import json
import os
import sys
from http.client import HTTPConnection


def main() -> None:
    prompt = " ".join(sys.argv[1:]) or "大语言模型的权重量化可以"
    body = {
        "model": "qwen27b-int4",
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": 64,
    }
    connection = HTTPConnection("127.0.0.1", int(os.getenv("PORT", "18640")), timeout=120)
    try:
        connection.request(
            "POST", "/v1/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        data = response.read().decode()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} {data}")
        print(prompt + json.loads(data)["choices"][0]["text"])
    finally:
        connection.close()


if __name__ == "__main__":
    main()
