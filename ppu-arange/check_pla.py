"""Compare the actual PLA output, updated state and offset contents bit for bit."""
import torch
from vllm.plugins import load_general_plugins


@torch.inference_mode()
def main():
    load_general_plugins()
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qwen
    from vllm_sail.attention.pla_decode import get_sail_cuda_pla_k_last_packed
    from cache_worker import install

    assert get_sail_cuda_pla_k_last_packed() is not None
    device = torch.device("cuda:0")
    original = qwen.fused_recurrent_gated_delta_rule_packed_decode
    cache = install(device)
    cached = qwen.fused_recurrent_gated_delta_rule_packed_decode
    assert cache.arange(2, device=device, dtype=torch.int32) is cache.offsets
    assert cache.arange(3, device=device, dtype=torch.int32).tolist() == [0, 1, 2]
    torch.manual_seed(42)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=device, dtype=dtype)

    for batch in (1, 2):
        state = rand(batch + 1, 48, 128, 128, dtype=torch.float32)
        other = state.clone()
        for _ in range(8):
            args = dict(mixed_qkv=rand(batch, 10240), a=rand(batch, 48),
                        b=rand(batch, 48), A_log=rand(48, dtype=torch.float32),
                        dt_bias=rand(48), scale=128**-0.5,
                        ssm_state_indices=torch.arange(1, batch+1, device=device,
                                                       dtype=torch.int32),
                        use_qk_l2norm_in_kernel=True)
            x = torch.zeros(batch, 1, 48, 128, device=device, dtype=torch.bfloat16)
            y = torch.zeros_like(x)
            xo, _ = original(**args, initial_state=state, out=x)
            yo, _ = cached(**args, initial_state=other, out=y)
            assert xo is x and yo is y
            for value in (x, y, state, other):
                assert torch.isfinite(value).all().item()
            assert torch.equal(x, y) and x.count_nonzero().item() > 0
            assert torch.equal(state, other)
            assert cache.offsets.tolist() == [0, 1]
        print("PASS batch", batch, "8 steps: output, state, offsets")


if __name__ == "__main__":
    main()
