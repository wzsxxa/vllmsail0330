# gemmmodel

`model.safetensors` 只含一个 FP32 张量 `weight`，形状为 `[2048, 1024]`。它是随机初始化的演示权重，未训练。运行 `python generate_weights.py` 可用 NumPy 和 Safetensors 重新生成，种子为 42，正态分布标准差为 1/√2048。

计算约定为 `y = x @ weight`，不加偏置或激活。输入形状为 `[..., 2048]`，输出为 `[..., 1024]`。若使用 PyTorch 的 `F.linear`，需传入 `weight.T`。
