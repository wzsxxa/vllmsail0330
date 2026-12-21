"""BF16 projections for arbitrary row counts. No dependency on request count."""
import torch
import triton
import triton.language as tl
from shapes import PROJECTIONS

GROUPS = {(n, k): g for n, k, g, _ in PROJECTIONS.values()}


@triton.jit
def _rows_mv(X, W, Y, M, N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr,
             ROWS: tl.constexpr, COLS: tl.constexpr):
    p = tl.program_id(0)
    n = (p % GROUP) * (N // GROUP) + p // GROUP
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    partial = tl.full((ROWS, COLS), 0., tl.float32)
    for j in tl.static_range(0, K, COLS):
        w = tl.load(W + n*K + j + cols).to(tl.float32)
        x = tl.load(X + rows[:, None]*K + j + cols[None, :],
                    rows[:, None] < M, 0.).to(tl.float32)
        partial += x * w[None, :]
    tl.store(Y + rows*N + n, tl.sum(partial, axis=1), rows < M)


@triton.jit
def _rows_mm(X, W, Y, M, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0., tl.float32)
    for j in range(0, K, BK):
        kk = j + tl.arange(0, BK)
        a = tl.load(X + rows[:, None] * K + kk[None, :], rows[:, None] < M, 0.)
        b = tl.load(W + cols[:, None] * K + kk[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, rows[:, None] < M)


def vector(x, w, out, size=1024, warps=8):
    n, k = w.shape
    m = x.shape[0]
    rows = min(triton.next_power_of_2(m), 8)
    _rows_mv[(n, triton.cdiv(m, rows))](x, w, out, m, n, k, GROUPS[n,k], rows, size,
                                        num_warps=warps)


def matrix(x, w, out, bn=64, bk=64, nw=4):
    n, k = w.shape
    m = x.shape[0]
    bm = max(16, min(triton.next_power_of_2(m), 64))
    _rows_mm[(n // bn, triton.cdiv(m, bm))](x, w, out, m, n, k, bm, bn, bk,
                                             num_warps=nw, num_stages=3)


def launch(x, w, out):
    """Choose by the token matrix, independent of how many requests produced it."""
    n, k = w.shape
    assert (n, k) in GROUPS and x.ndim == 2 and x.shape[1] == k
    assert x.is_contiguous() and w.is_contiguous() and out.is_contiguous()
    m = x.shape[0]
    assert out.shape == (m, n) and x.dtype == w.dtype == out.dtype == torch.bfloat16
    if not m:
        return
    if m <= 2:
        vector(x, w, out)
    else:
        # The matrix tile covers multiple tokens and output columns. All four
        # weight shapes are divisible by BN and BK. Last M tile is masked.
        bk = 256 if k == 5120 and m <= 16 else 128 if m <= 16 else 64
        matrix(x, w, out, bn=64 if m <= 16 else 128, bk=bk, nw=4)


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
