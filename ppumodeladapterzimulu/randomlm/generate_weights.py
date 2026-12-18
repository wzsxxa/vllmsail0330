"""Build an offline byte-level tokenizer and one-layer random checkpoint."""
import json
import string
from itertools import product
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent


def build_tokenizer(size):
    specials = ["<pad>", "<s>", "</s>", "<unk>"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {s: i for i, s in enumerate(specials + alphabet)}
    # Deterministic two-character merges, no training corpus or network required.
    chars = string.ascii_letters + string.digits + string.punctuation
    merges = []
    for a, b in product(chars, repeat=2):
        if len(vocab) == size:
            break
        merges.append((a, b))
        vocab[a + b] = len(vocab)
    if len(vocab) != size:
        raise ValueError("Unsupported vocabulary size")
    backend = Tokenizer(models.BPE(vocab, merges, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", bos_token="<s>",
        eos_token="</s>", unk_token="<unk>", model_max_length=2048,
    )
    tokenizer.save_pretrained(str(ROOT))


def main():
    c = json.loads((ROOT / "config.json").read_text())
    h, mid, vocab = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    q = c["head_dim"] * c["num_attention_heads"]
    kv = c["head_dim"] * c["num_key_value_heads"]
    rng = torch.Generator().manual_seed(42)

    def matrix(rows, cols):
        return (torch.randn(rows, cols, generator=rng) * 0.02).bfloat16()

    def norm():
        return torch.ones(h, dtype=torch.bfloat16)

    weights = {
        "embed_tokens.weight": matrix(vocab, h),
        "layers.0.input_norm.weight": norm(),
        "layers.0.self_attn.qkv_proj.weight": matrix(q + 2 * kv, h),
        "layers.0.self_attn.o_proj.weight": matrix(h, q),
        "layers.0.post_norm.weight": norm(),
        "layers.0.mlp.gate_up_proj.weight": matrix(2 * mid, h),
        "layers.0.mlp.down_proj.weight": matrix(h, mid),
        "norm.weight": norm(),
        "lm_head.weight": matrix(vocab, h),
    }
    build_tokenizer(vocab)
    save_file(weights, str(ROOT / "model.safetensors"), metadata={"format": "pt"})
    print("RandomLM parameters:", sum(w.numel() for w in weights.values()))


if __name__ == "__main__":
    main()
