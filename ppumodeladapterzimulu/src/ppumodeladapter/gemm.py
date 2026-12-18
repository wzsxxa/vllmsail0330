from torch import Tensor, empty, float32, nn


class GemmModel(nn.Module):
    """Single inference-only projection. The checkpoint stores [in, out]."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.weight = nn.Parameter(
            empty(input_dim, output_dim, dtype=float32), requires_grad=False
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.shape[-1] != self.weight.shape[0]:
            raise ValueError(f"Expected last dimension {self.weight.shape[0]}, got {x.shape}")
        return x @ self.weight
