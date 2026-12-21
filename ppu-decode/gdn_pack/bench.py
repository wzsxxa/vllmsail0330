"""Measure with the round2 harness, always replay this run's FA baseline."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "round2"))
import client
from replay import replay


if __name__ == "__main__":
    client.DEST = ROOT / ".local" / client.TAG
    baseline = client.DEST.parent / sys.argv[2]
    os.environ.pop("REPLAY", None)
    client.main()
    prompts = json.loads((client.DEST / "prompts.json").read_text())
    replay(client.post, client.DEST, baseline, prompts, baseline)
