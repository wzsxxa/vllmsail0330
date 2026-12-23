"""将采集或量化逻辑限制在当前 vLLM Worker 内。"""

import os

import torch
from vllm.v1.worker.gpu_worker import Worker


class LabWorker(Worker):
    def init_device(self):
        result = super().init_device()
        if os.environ["INT8_MODE"] != "capture":
            from . import weights

            weights.install()
        return result

    @torch.inference_mode()
    def load_model(self, **kwargs):
        result = super().load_model(**kwargs)
        mode = os.environ["INT8_MODE"]
        if mode == "capture":
            from .calib import start

            start(self.get_model())
        else:
            from .weights import convert

            convert(self.get_model(), mode)
        return result
