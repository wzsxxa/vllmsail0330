"""Random BF16 single-token comparison with the FA baseline's generated kernels."""
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "round2"))
import norm
from check_norm import measure
from generated.gate import triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_silu_0 as base_gate
from generated.post import triton_red_fused__to_copy_add_fused_add_rms_norm_1 as base_post
from generated.next_input import triton_red_fused__to_copy_add_fused_add_rms_norm_3 as base_next

EPS = 1e-6
N = 256
SEED = 838


def compare(x, y):
    x, y = x.double(), y.double()
    delta = x - y
    assert torch.isfinite(delta).all()
    return dict(elements=x.numel(), different=int((x != y).sum()),
                max_abs=float(delta.abs().max()), rel_l2=float(delta.norm() / x.norm()))


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


@torch.inference_mode()
def run():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.set_stream(torch.cuda.Stream())

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    # Independent attention output, residual, and MLP contribution.
    # The MLP contribution stays identical across both paths.
    x, r, m = (rand(N, 5120) for _ in range(3))
    w1, w2 = rand(5120), rand(5120)
    h, wg = rand(N, 48, 128), rand(128)
    z = rand(N, 16384)[:, 10240:].view(N, 48, 128)
    assert z.stride() == (16384, 128, 1)
    post, residual, next_y, next_sum = [torch.empty_like(x) for _ in range(4)]
    old_post, old_next, old_sum = [torch.empty_like(x) for _ in range(3)]
    gate, old_gate = torch.empty_like(h), torch.empty_like(h)

    # Call the generated JIT functions directly. Running the outer autotuner
    # on one token can choose a different tile from the cached service graph.
    residual_cfg = dict(XBLOCK=1, R0_BLOCK=2048, num_warps=16, num_stages=1)
    gate_cfg = dict(XBLOCK=8, num_warps=2, num_stages=1)

    def ref_post(i):
        base_post.fn[(1,)](x[i], r[i], w1, old_post[i], 1, 5120, **residual_cfg)

    def ref_next(i, a, b, s, y):
        base_next.fn[(1,)](m[i], a, b, w2, s[i], y[i], 1, 5120, **residual_cfg)

    def ref_pair(i):
        ref_post(i)
        ref_next(i, x[i], r[i], old_sum, old_next)

    def new_pair(i):
        norm.residual(x[i], r[i], w1, post[i], residual[i], EPS, 8192, 16)
        norm.residual(m[i], residual[i], w2, next_y[i], next_sum[i], EPS, 8192, 16)

    def ref_gate(i):
        base_gate.fn[(6,)](h[i], wg, z[i], old_gate[i], 48, 128, **gate_cfg)

    def new_gate(i):
        norm.gated(h[i], z[i], wg, gate[i], EPS, 1, 1)

    paths = dict(original_pair=ref_pair, hand_pair=new_pair, original_gate=ref_gate,
                 hand_gate=new_gate)
    for j in range(N):
        for fn in paths.values():
            fn(slice(j, j + 1))
    torch.cuda.synchronize()
    timing = {key: measure(lambda: fn(slice(0, 1))) for key, fn in paths.items()}

    # Isolate the extra BF16 rounding: feed the baseline second kernel the
    # exact same intermediate as the hand kernel, with zero as the other addend.
    same_next, same_sum = torch.empty_like(x), torch.empty_like(x)
    zero = torch.zeros_like(x[:1])
    for j in range(N):
        i = slice(j, j + 1)
        ref_next(i, residual[i], zero, same_sum, same_next)

    # Compare actual BF16 outputs, then check both against the mathematical FP64 path.
    x, r, m, w1, w2, h, wg, z = [a.cpu().double() for a in (x, r, m, w1, w2, h, wg, z)]
    raw = x + r
    full = m + raw
    rounded = m + raw.bfloat16().double()
    tests = {
        "post": (old_post, post, rms(raw) * (1 + w1)),
        "gate": (old_gate, gate, rms(h) * wg * torch.nn.functional.silu(z)),
        "next_input": (old_next, next_y, rms(full) * (1 + w2)),
        "next_sum": (old_sum, next_sum, full),
    }
    quality = {}
    for key, (original, hand, reference) in tests.items():
        a, b = original.cpu(), hand.cpu()
        quality[key] = dict(original_vs_hand=compare(a, b),
                            fp64_vs_original=compare(reference, a),
                            fp64_vs_hand=compare(reference, b))
    return dict(device=os.environ["CUDA_VISIBLE_DEVICES"], seed=SEED, tokens=N,
                eps=EPS, dtype="bfloat16", microseconds=timing, quality=quality,
                original_launch=dict(residual=residual_cfg, gate=gate_cfg),
                rounded_reference_vs_hand=compare(rms(rounded) * (1 + w2), next_y.cpu()),
                same_intermediate_next=compare(same_next.cpu(), next_y.cpu()),
                same_intermediate_sum=compare(same_sum.cpu(), next_sum.cpu()),
                residual_check=compare(raw.bfloat16(), residual.cpu()))


if __name__ == "__main__":
    data = run()
    dest = ROOT / ".local"
    dest.mkdir(exist_ok=True)
    (dest / "micro.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))
