"""BF16 residual addition/Gemma RMS and gated GDN output normalization."""
import torch
import triton
import triton.language as tl


@triton.jit
def _residual_rms(X, R, W, Y, Sum, EPS: tl.constexpr, CHUNK: tl.constexpr):
    off = tl.program_id(0) * 5120
    t = tl.arange(0, CHUNK)
    total = tl.full((CHUNK,), 0., tl.float32)
    values = ()
    weights = ()
    for i in tl.static_range(0, 5120, CHUNK):
        col = t + i
        x = tl.load(X + off + col, col < 5120, 0.).to(tl.float32)
        r = tl.load(R + off + col, col < 5120, 0.).to(tl.float32)
        w = tl.load(W + col, col < 5120, 0.).to(tl.float32)
        value = x + r
        tl.store(Sum + off + col, value, col < 5120)
        values += (value,)
        weights += (w + 1.,)
        total += value * value
    scale = tl.rsqrt(tl.sum(total, axis=0) * (1./5120.) + EPS)
    for i in tl.static_range(0, 5120, CHUNK):
        out = values[i//CHUNK] * scale * weights[i//CHUNK]
        tl.store(Y + off + t + i, out, t+i < 5120)


@triton.jit
def _gate_rms(X, Z, W, Y, EPS: tl.constexpr, STRIDE: tl.constexpr, ROWS: tl.constexpr):
    head = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, 128)
    addr = head[:, None] * 128 + c[None, :]
    z_addr = ((head // 48) * STRIDE + (head % 48) * 128)[:, None] + c[None, :]
    z = tl.load(Z + z_addr).to(tl.float32)
    x = tl.load(X + addr).to(tl.float32)
    w = tl.load(W + c).to(tl.float32)
    act = z * tl.sigmoid(z)
    norm = tl.rsqrt(tl.sum(x*x, axis=1) * (1./128.) + EPS)
    tl.store(Y + addr, x * norm[:, None] * w[None, :] * act)


def residual(x, r, w, y, s, eps, chunk, warps):
    assert x.is_contiguous() and r.is_contiguous() and w.is_contiguous()
    assert x.shape == r.shape and x.shape[-1] == 5120 and w.shape == (5120,)
    _residual_rms[(x.numel()//5120,)](x,r,w,y,s,eps,chunk,num_warps=warps)


def gated(x, z, w, y, eps, rows, warps):
    assert x.shape == z.shape and x.shape[1:] == (48,128)
    assert x.is_contiguous() and w.is_contiguous() and z.stride()[1:] == (128,1)
    _gate_rms[(x.numel()//128//rows,)](x,z,w,y,eps,z.stride(0),rows,num_warps=warps)


def install(use_residual=True, use_gate=True):
    """Use only on this model. Keep the first norm and Q/K normalization unchanged."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNormGated

    @torch.library.custom_op("decode_lab::residual_rms", mutates_args=())
    def fused(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor,
              eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        y, s = torch.empty_like(x), torch.empty_like(x)
        residual(x, r, w, y, s, eps, 8192, 16)
        return y, s

    @fused.register_fake
    def fake_fused(x, r, w, eps):
        return torch.empty_like(x), torch.empty_like(x)

    @torch.library.custom_op("decode_lab::gate_rms", mutates_args=())
    def gate(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        y = torch.empty_like(x)
        gated(x, z, w, y, eps, 1, 1)
        return y

    @gate.register_fake
    def fake_gate(x, z, w, eps):
        return torch.empty_like(x)

    previous = GemmaRMSNorm.forward_native
    previous_gate = RMSNormGated.forward_native

    def norm(self, x, residual=None):
        if (residual is not None and x.ndim == 2 and self.weight.shape == (5120,)
                and x.dtype == residual.dtype == self.weight.dtype == torch.bfloat16):
            return fused(x, residual, self.weight, self.variance_epsilon)
        return previous(self, x, residual)

    def gated_norm(self, x, z=None):
        if (z is not None and self.norm_before_gate and self.group_size is None
                and self.activation in ("silu","swish") and self.weight.shape == (128,)
                and x.ndim == 3 and x.shape[1:] == (48,128)
                and x.dtype == z.dtype == self.weight.dtype == torch.bfloat16):
            return gate(x, z, self.weight, self.eps)
        return previous_gate(self, x, z)

    if use_residual:
        GemmaRMSNorm.forward_native = norm
    if use_gate:
        RMSNormGated.forward_native = gated_norm
