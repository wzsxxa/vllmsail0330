"""读取本地题集。仅在指定 --download 且未传本地路径时下载对应题集。"""

import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

CE_REV = "617524a00b307ff6f9933702f724131fe12ca7ce"
CE_URL = "https://huggingface.co/datasets/ceval/ceval-exam/resolve/" + CE_REV
CE_API = "https://huggingface.co/api/datasets/ceval/ceval-exam/revision/" + CE_REV
GSM_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
GSM_HASH = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def fetch(url):
    import requests

    for attempt in range(4):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 + attempt)


def read_ceval():
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(
        item["rfilename"]
        for item in json.loads(fetch(CE_API))["siblings"]
        if "/val-" in item["rfilename"] and item["rfilename"].endswith(".parquet")
    )
    if len(files) != 52:
        raise RuntimeError("需要 C-Eval 验证集的 52 个学科分片")

    def part(name):
        table = pq.read_table(pa.BufferReader(fetch(CE_URL + "/" + name)))
        return [dict(row, subject=name.split("/")[0]) for row in table.to_pylist()]

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        return [r for section in pool.map(part, files) for r in section]


def prepare(args, runtime):
    if "ceval" in args.tests:
        if args.ceval:
            rows = json.loads(Path(args.ceval).expanduser().read_text(encoding="utf-8"))
        elif args.download:
            rows = read_ceval()
        else:
            raise ValueError("提供 --ceval /path/to/val.json 或 --download")
        required = {"id", "subject", "question", "answer", "A", "B", "C", "D"}
        if len(rows) != 1346 or not all(required.issubset(r) for r in rows):
            raise ValueError("C-Eval 输入需包含 1346 题及学科、题号、题干、选项和答案")
        if len({r["subject"] for r in rows}) != 52:
            raise ValueError("C-Eval 需要覆盖 52 个学科")
        (runtime / "ceval").mkdir()
        (runtime / "ceval/val.json").write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf-8"
        )
    if "gsm" in args.tests:
        if args.gsm:
            data = Path(args.gsm).expanduser().read_bytes()
        elif args.download:
            data = fetch(GSM_URL)
        else:
            raise ValueError("提供 --gsm /path/to/test.jsonl 或 --download")
        if hashlib.sha256(data).hexdigest() != GSM_HASH:
            raise ValueError("请使用原始 GSM8K test.jsonl")
        (runtime / "test.jsonl").write_bytes(data)
