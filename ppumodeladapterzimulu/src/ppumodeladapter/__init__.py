"""External vLLM plugin for the GEMM demo."""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model("GemmModel", "ppumodeladapter.gemm:GemmModel")
