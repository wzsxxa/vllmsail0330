"""Run the optimized operators with vLLM's ordinary execution and sampling methods."""
from vllm.v1.worker.gpu_worker import Worker

from lab_worker import LabWorker
from static_worker import StaticPosition


class ServeWorker(LabWorker):
    # Skip the profiling and teacher-forcing harness in the public entry point.
    execute_model = Worker.execute_model
    sample_tokens = Worker.sample_tokens


class FixedServeWorker(StaticPosition, ServeWorker):
    pass
