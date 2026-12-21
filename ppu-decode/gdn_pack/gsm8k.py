"""GSM8K test rows 1..100 in original order, one request at a time."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
TEST = ROOT / ".local" / "test.jsonl"
SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
SUFFIX = ("\n\nSolve this step by step. Keep the calculation brief. "
          "On the last line write #### followed by the numeric answer only, without units.")
LIMIT = 1024
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def extract(text):
    last = text.strip().split("\n")[-1].strip()
    if not last.startswith("####"):
        return None
    value = last[4:].strip()
    if NUMBER.fullmatch(value):
        return format(Decimal(value.replace(",", "")), "f")
    return None


def matches(pred, gold):
    return pred is not None and Decimal(pred) == Decimal(gold)


def dataset():
    data = TEST.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected GSM8K test data")
    records = data.splitlines()
    assert len(records) == 1319
    for i, line in enumerate(records[:100], 1):
        sample = json.loads(line)
        gold = extract(sample["answer"])
        assert gold is not None
        yield i, sample["question"] + SUFFIX, gold


def run(tag):
    sys.path.insert(0, str(ROOT.parent / "round2"))
    from client import chat_ids, post, sha

    dest = ROOT / ".local" / tag
    correct = 0
    with (dest / "gsm8k.jsonl").open("x", buffering=1) as out:
        for i, prompt, gold in dataset():
            ids = chat_ids(prompt)
            assert len(ids) + LIMIT <= 2048
            with post("/v1/completions", prompt=ids, temperature=0, max_tokens=LIMIT,
                      ignore_eos=False, return_token_ids=True) as f:
                response = json.load(f)
            choice, = response["choices"]
            pred = extract(choice["text"])
            ok = matches(pred, gold)
            correct += ok
            tokens = choice["token_ids"]
            row = dict(id=i, prompt_sha256=sha(ids), output_sha256=sha(tokens),
                       tokens=len(tokens), finish=choice["finish_reason"],
                       gold=gold, prediction=pred, correct=ok, text=choice["text"])
            print(json.dumps(row, ensure_ascii=False), file=out)
            if i == 1 or i % 10 == 0 or not ok:
                print(tag, "GSM8K", correct, "/", i, "last", pred, gold,
                      row["finish"], len(tokens), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
