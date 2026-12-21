"""TP=1 Qwen3.8-27B. Each tuple is (output width, input width, row groups, calls)."""
PROJECTIONS = {
    "attention_qkv": (14336, 5120, 128, 16),
    "output": (5120, 6144, 128, 64),
    "gate_up": (34816, 5120, 64, 64),
    "down": (5120, 17408, 256, 64),
}
