"""One request at a time. Only the separate trace request arms the profiler."""
from itertools import islice
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent.parent / "round2"), str(ROOT.parent.parent)]
import client
from gdn_pack import gsm8k


def evaluate(dest):
    # Share the question template and scoring rules, with the dataset cached here.
    gsm8k.TEST = ROOT / ".local" / "test.jsonl"
    score = 0
    with (dest / "gsm8k.jsonl").open("x", buffering=1) as out:
        for i, prompt, gold in islice(gsm8k.dataset(), 20):
            ids = client.chat_ids(prompt)
            assert len(ids) + gsm8k.LIMIT <= 2048
            with client.post("/v1/completions", prompt=ids, temperature=0,
                             max_tokens=gsm8k.LIMIT, ignore_eos=False, return_token_ids=True) as f:
                choice, = json.load(f)["choices"]
            pred = gsm8k.extract(choice["text"])
            correct = gsm8k.matches(pred, gold)
            score += correct
            row = dict(id=i, prompt_sha256=client.sha(ids), gold=gold, prediction=pred,
                       correct=correct, output_sha256=client.sha(choice["token_ids"]),
                       finish=choice["finish_reason"], tokens=len(choice["token_ids"]),
                       text=choice["text"])
            print(json.dumps(row), file=out)
            print(dest.name, "GSM8K", score, "/", i, pred, gold, row["finish"], flush=True)


if __name__ == "__main__":
    dest = client.DEST = ROOT / ".local" / client.TAG
    prompts = [client.chat_ids(p) for p in client.LONG]
    client.run("warmup", prompts[0], 64)
    for i, ids in enumerate(prompts):
        client.run(f"p{i}", ids)
    (dest / "device").write_text(os.environ["CUDA_VISIBLE_DEVICES"])
    (dest / "arm.json").write_text(json.dumps({"rows": 1}))
    client.run("profile", prompts[0], 64)
    assert (dest / "batch1.json.gz").is_file()
    evaluate(dest)
