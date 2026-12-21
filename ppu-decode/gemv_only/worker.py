"""Use only the original round3 mv mode, alongside the standard FA backend."""
from window_worker import WindowWorker


class GemvWorker(WindowWorker):
    def init_device(self):
        result = super().init_device()
        from projections import install
        install("mv")
        print("Installed GEMV only (mv)", flush=True)
        return result
