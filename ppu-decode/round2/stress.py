"""Check page boundaries, short prefill, new request state, and long continuations."""
import json
from client import DEST, TAG, chat_ids, run
from prompts import LONG

prefix = chat_ids(LONG[0])
run("warmup", prefix, 64)
# Build a repeatable plain token stream once, then slice at exact lengths.
body = chat_ids(" ".join(LONG * 10))
assert len(body) >= 1984
data = []
for n in (1, 2, 15, 16, 17, 64, 512, 768, 783, 784, 785, 1024, 1536, 1984):
    data.append(run(f"len{n}", body[:n], 48))
for i in (0, 1, 5):
    data.append(run(f"long{i}", chat_ids(LONG[i]), 1024))
data.append(run("repeat", body[:1], 48))
assert data[0]["output_hash"] == data[-1]["output_hash"]
(DEST/"stress.json").write_text(json.dumps(data))
print(TAG, "boundary and long-generation probes complete")
