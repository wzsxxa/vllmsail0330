"""Diagnostics for the 0.33 V2 worker. Never active during timing."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from ops_worker import OpsWorker
from window_worker import WindowWorker


class Teacher:
    def __init__(self, sampler, ids):
        self.original = sampler
        self.ids = ids
        self.pos = 0
        self.logits = None

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, logits, input_batch):
        assert input_batch.num_reqs == 1 and logits.shape == (1,248320)
        if self.logits is None:
            self.logits = logits.new_empty((len(self.ids), logits.shape[-1]))
        self.logits[self.pos].copy_(logits[0])
        output = self.original(logits, input_batch)
        assert output.sampled_token_ids.numel() == 1
        output.sampled_token_ids.fill_(self.ids[self.pos])
        self.pos += 1
        return output


class Diagnostics:
    teacher = None

    def execute_model(self, scheduler_output):
        if scheduler_output.scheduled_new_reqs:
            root = Path(os.environ["PPU_PROFILE_DIR"])
            control = root / "force.json"
            if control.exists():
                assert self.teacher is None
                plan = json.loads(control.read_text())
                control.unlink()
                assert plan["index"] in (0,3,6)
                self.logit_path = root / f"p{plan['index']}.npy"
                assert not self.logit_path.exists()
                self.teacher = Teacher(self.model_runner.sampler, plan["ids"])
                self.model_runner.sampler = self.teacher
        return super().execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        result = super().sample_tokens(grammar_output)
        t = self.teacher
        if t is not None and t.pos == len(t.ids):
            self.model_runner.sampler = t.original
            self.teacher = None
            np.save(self.logit_path, t.logits.float().cpu().numpy())
        return result


class CheckWorker(Diagnostics, WindowWorker):
    pass


class CheckPackWorker(Diagnostics, OpsWorker):
    pass
