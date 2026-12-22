"""Route eligible vLLM linear calls to the BF16 projection kernels."""
import torch

from .kernels import GROUPS, launch


def install():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    original = UnquantizedLinearMethod.apply

    @torch.library.custom_op("projection_lab::project_rows", mutates_args=())
    def project(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        flat = x.contiguous().view(-1, w.shape[1])
        out = flat.new_empty((flat.shape[0], w.shape[0]))
        launch(flat, w, out)
        return out.view(*x.shape[:-1], w.shape[0])

    @project.register_fake
    def fake(x, w):
        return x.new_empty((*x.shape[:-1], w.shape[0]))

    def apply(self, layer, x, bias=None):
        w = layer.weight
        if (bias is None and w.dtype == x.dtype == torch.bfloat16
                and tuple(w.shape) in GROUPS and w.is_contiguous()):
            return project(x, w)
        return original(self, layer, x, bias)

    UnquantizedLinearMethod.apply = apply
    print("Installed multi-row projection kernels", flush=True)
