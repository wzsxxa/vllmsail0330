"""Profile only when armed, after multiple independent requests reach decode."""
import json
import os
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker


class CheckWorker(Worker):
    plan = None
    active = None
    recording = False

    def execute_model(self, scheduler_output):
        s = scheduler_output
        if s.scheduled_new_reqs and self.plan is None:
            dest = Path(os.environ["GEMV_DIR"])
            arm = dest / "arm.json"
            if arm.exists():
                self.plan = json.loads(arm.read_text())
                arm.unlink()
                self.steps = 0
                self.dest = dest
        if self.plan is not None and s.num_scheduled_tokens:
            sizes = s.num_scheduled_tokens
            if len(sizes) == self.plan["rows"] and all(v == 1 for v in sizes.values()):
                self.steps += 1
                if self.steps == 12:
                    torch.cuda.synchronize()
                    self.active = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA,
                                                                     torch.profiler.ProfilerActivity.CPU])
                    self.active.start()
                    self.recording = True
                    self.ids = set(sizes)
                    self.record = []
                if self.recording:
                    assert self.ids == set(sizes)
                    self.record.append(list(sizes.values()))
                    name = f"decode_{len(sizes)}_{self.steps}"
                    with torch.profiler.record_function(name):
                        return super().execute_model(s)
            elif self.recording:
                raise RuntimeError("Batch changed during profile")
        return super().execute_model(s)

    def sample_tokens(self, grammar_output):
        output = super().sample_tokens(grammar_output)
        if self.recording and len(self.record) == 4:
            torch.cuda.synchronize()
            self.active.stop()
            name = self.dest / f"batch{self.plan['rows']}"
            self.active.export_chrome_trace(str(name) + ".json.gz")
            name.with_suffix(".json").write_text(json.dumps(self.record))
            self.recording = False
            self.plan = self.active = None
        return output


class GemvWorker(CheckWorker):
    def init_device(self):
        result = super().init_device()
        from gemv_adapter.patch import install
        install()
        return result
