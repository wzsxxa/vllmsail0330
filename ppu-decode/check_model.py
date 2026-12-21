"""Check that the local checkpoint matches the shapes assumed by the kernels."""
import json
from pathlib import Path
import sys

TEXT = dict(model_type="qwen3_5_text", dtype="bfloat16", hidden_size=5120,
            intermediate_size=17408, num_hidden_layers=64, head_dim=256,
            num_attention_heads=24, num_key_value_heads=4, vocab_size=248320,
            linear_num_key_heads=16, linear_num_value_heads=48,
            linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
            full_attention_interval=4, hidden_act="silu", attn_output_gate=True,
            attention_bias=False, tie_word_embeddings=False,
            layer_types=(["linear_attention"]*3+["full_attention"])*16)


def check(path):
    config = json.loads((path / "config.json").read_text())
    if config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("Expected Qwen3_5ForConditionalGeneration")
    text = config.get("text_config",{})
    if config.get("quantization_config") or text.get("quantization_config"):
        raise ValueError("Only non-quantized BF16 weights are supported")
    bad = [key for key,expected in TEXT.items() if text.get(key)!=expected]
    if bad:
        raise ValueError("Unsupported text configuration entries: "+", ".join(bad))
    index = json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
    missing = [name for name in set(index.values()) if not (path/name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoint shards: {sorted(missing)}")


if __name__ == "__main__":
    root = Path(sys.argv[1]).expanduser().resolve()
    check(root)
    print(root)
