"""vLLM 0.33 single-request profiling worker. No global patching."""
import json
import os
from pathlib import Path
import tempfile

import torch
from vllm.v1.worker.gpu_worker import Worker


class WindowWorker(Worker):
    active = None
    plan = None
    pending = None

    def execute_model(self, scheduler_output):
        s = scheduler_output
        if self.rank != 0 or not s.num_scheduled_tokens:
            return super().execute_model(s)
        if s.scheduled_new_reqs:
            root = Path(os.environ["PPU_PROFILE_DIR"])
            control = root / "arm.json"
            self.plan = None
            if control.exists():
                plan = json.loads(control.read_text())
                control.unlink()
                req, = s.scheduled_new_reqs
                self.prompt = len(req.prompt_token_ids)
                self.target = req.req_id
                if req.num_computed_tokens or s.num_scheduled_tokens != {self.target: self.prompt}:
                    raise RuntimeError("Expected one complete uncached prefill")
                self.plan = plan
                self.dest = root / plan["name"]
                self.dest.mkdir(exist_ok=True)
                self.step = 0
        elif self.plan:
            if self.target not in s.num_scheduled_tokens:
                self.plan = None
            else:
                cached = s.scheduled_cached_reqs
                idx = cached.req_ids.index(self.target)
                self.step += 1
                if (s.num_scheduled_tokens != {self.target: 1}
                        or cached.num_computed_tokens[idx] != self.prompt + self.step - 1):
                    raise RuntimeError("Expected sequential single-token decode")
        if not self.plan:
            return super().execute_model(s)
        i = self.step
        start, count = self.plan["start"], self.plan["count"]
        if i == 0 or start <= i < start + count:
            phase = "prefill" if i == 0 else f"decode_{start}_{start+count-1}"
            if self.active is None:
                torch.cuda.synchronize()
                self.active = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True, with_stack=False)
                self.active.start()
            self.pending = (phase, i == 0 or i == start + count - 1)
            with torch.profiler.record_function(f"step_{i}_forward"):
                return super().execute_model(s)
        return super().execute_model(s)

    def sample_tokens(self, grammar_output):
        if not self.pending:
            return super().sample_tokens(grammar_output)
        phase, last = self.pending
        self.pending = None
        with torch.profiler.record_function(f"step_{self.step}_sample"):
            output = super().sample_tokens(grammar_output)
        if last:
            torch.cuda.synchronize()
            self.active.stop()
            path = self.dest / f"{phase}_rank0.pt.trace.json.gz"
            with tempfile.TemporaryDirectory() as tmp:
                raw = Path(tmp) / "capture.json.gz"
                self.active.export_chrome_trace(str(raw))
                path.write_bytes(raw.read_bytes())
            self.active = None
            if self.step:
                self.plan = None
        return output
