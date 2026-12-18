"""Single-device decoder with packed QKV and gate/up checkpoint weights."""
from collections.abc import Iterable

from torch import Tensor, nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead, VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix


class RandomAttention(nn.Module):
    def __init__(self, cfg: VllmConfig, prefix: str):
        super().__init__()
        c = cfg.model_config.hf_config
        h, d = c.hidden_size, c.head_dim
        q, kv = c.num_attention_heads, c.num_key_value_heads
        self.widths = (q * d, kv * d, kv * d)
        self.qkv_proj = QKVParallelLinear(
            h, d, q, kv, bias=False, prefix=f"{prefix}.qkv_proj"
        )
        self.rope = get_rope(
            d, max_position=c.max_position_embeddings,
            rope_parameters=c.rope_parameters, is_neox_style=True,
        )
        # vLLM supplies the per-step attention metadata and KV cache.
        self.attn = Attention(
            q, d, d ** -0.5, num_kv_heads=kv,
            cache_config=cfg.cache_config, prefix=f"{prefix}.attn",
        )
        self.o_proj = RowParallelLinear(q * d, h, bias=False, prefix=f"{prefix}.o_proj")

    def forward(self, positions: Tensor, x: Tensor) -> Tensor:
        packed, _ = self.qkv_proj(x)
        q, k, v = packed.split(self.widths, dim=-1)
        q, k = self.rope(positions, q, k)
        out, _ = self.o_proj(self.attn(q, k, v))
        return out


class RandomMLP(nn.Module):
    def __init__(self, c, prefix: str):
        super().__init__()
        h, mid = c.hidden_size, c.intermediate_size
        self.gate_up_proj = MergedColumnParallelLinear(
            h, [mid, mid], bias=False, prefix=f"{prefix}.gate_up_proj"
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(mid, h, bias=False, prefix=f"{prefix}.down_proj")

    def forward(self, x: Tensor) -> Tensor:
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act(gate_up))
        return out


class RandomDecoderLayer(nn.Module):
    def __init__(self, cfg: VllmConfig, prefix: str):
        super().__init__()
        c = cfg.model_config.hf_config
        self.input_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.self_attn = RandomAttention(cfg, f"{prefix}.self_attn")
        self.post_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = RandomMLP(c, f"{prefix}.mlp")

    def forward(self, positions: Tensor, x: Tensor) -> Tensor:
        x = x + self.self_attn(positions, self.input_norm(x))
        return x + self.mlp(self.post_norm(x))


class RandomLMForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        c = vllm_config.model_config.hf_config
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("RandomLM requires TP=1 and PP=1")
        if c.num_hidden_layers != 1:
            raise ValueError("RandomLM expects one decoder layer")
        self.embed_tokens = VocabParallelEmbedding(
            c.vocab_size, c.hidden_size, prefix=maybe_prefix(prefix, "embed_tokens")
        )
        self.layers = nn.ModuleList([
            RandomDecoderLayer(vllm_config, maybe_prefix(prefix, "layers.0"))
        ])
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = ParallelLMHead(
            c.vocab_size, c.hidden_size, prefix=maybe_prefix(prefix, "lm_head")
        )
        self.logits_processor = LogitsProcessor(c.vocab_size)

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        x = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        for layer in self.layers:
            x = layer(positions, x)
        return self.norm(x)

    def compute_logits(self, hidden_states: Tensor) -> Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if name not in params or name in loaded or params[name].shape != tensor.shape:
                raise ValueError(f"Invalid RandomLM tensor {name} {tuple(tensor.shape)}")
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        if missing := params.keys() - loaded:
            raise ValueError(f"Missing weights: {sorted(missing)}")
        return loaded
