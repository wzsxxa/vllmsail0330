"""Only replace the two RMSNorm implementations. No projection or attention patches."""
from window_worker import WindowWorker


class RmsWorker(WindowWorker):
    def init_device(self):
        result = super().init_device()
        from norm import install
        install(use_residual=True, use_gate=True, match=False)
        print("Installed residual and gated RMSNorm only", flush=True)
        return result
