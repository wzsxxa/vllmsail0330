"""Compare teacher-forced logits across workers for identical decode histories."""
import json
from pathlib import Path
import numpy as np


def log_probs(logits):
    peak = logits.max(axis=-1, keepdims=True)
    a = logits - peak
    return a - np.log(np.exp(a).sum(axis=-1, keepdims=True))


def compare(ref, trial, ids):
    a = np.load(ref, mmap_mode="r")
    b = np.load(trial, mmap_mode="r")
    assert a.shape == b.shape == (len(ids), 248320)
    values = []
    for i in range(0, len(ids), 8):
        x = log_probs(a[i:i+8].astype(np.float64))
        y = log_probs(b[i:i+8].astype(np.float64))
        assert np.isfinite(x).all() and np.isfinite(y).all()
        kl = (np.exp(x) * (x-y)).sum(axis=1)
        for j in range(len(x)):
            token = ids[i+j]
            values.append(dict(kl=float(kl[j]), agree=bool(x[j].argmax()==y[j].argmax()),
                               match=bool(y[j].argmax()==token), ref_nll=float(-x[j,token]),
                               nll=float(-y[j,token])))
    # Index 0 comes from prefill. Keep it apart from one-token decode.
    return dict(prefill=values[0], decode=values[1:])


def replay(post, dest, reference, prompts, source):
    results = {}
    for i in (0,3,6):
        data = json.loads((source / f"p{i}.json").read_text())
        assert json.loads((source / "prompts.json").read_text())[i] == prompts[i]
        ids = data["ids"][:160]
        (dest / "force.json").write_text(json.dumps(dict(index=i, ids=ids)))
        with post("/v1/completions", prompt=prompts[i], max_tokens=len(ids), ignore_eos=True,
                  temperature=0, return_token_ids=True) as f:
            answer = json.load(f)["choices"][0]["token_ids"]
        assert answer == ids
        row = compare(reference / f"p{i}.npy", dest / f"p{i}.npy", ids)
        results[i] = row
        print(dest.name, i, "agree", sum(t["agree"] for t in row["decode"]), flush=True)
    (dest / "replay.json").write_text(json.dumps(results))
