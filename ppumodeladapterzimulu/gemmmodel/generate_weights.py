"""Generate the demo checkpoint for y = x @ weight."""
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    weight = rng.standard_normal((2048, 1024), dtype=np.float32)
    weight /= np.sqrt(np.float32(weight.shape[0]))
    save_file({"weight": weight}, str(Path(__file__).with_name("model.safetensors")),
              metadata={"format": "pt"})
