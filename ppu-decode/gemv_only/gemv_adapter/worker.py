"""vLLM Worker with just the projection patch, without profiling hooks."""
from vllm.v1.worker.gpu_worker import Worker


class GemvWorker(Worker):
    def init_device(self):
        result = super().init_device()
        from .patch import install
        install()
        return result
