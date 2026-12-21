# 只合并 GDN 的 QKVZ 和 BA 输入投影

直接看 [worker.py](worker.py)。这个实验只改 48 个 GDN 层的输入投影，沿用原来的卷积、递推计算和输出投影。

## 按执行顺序读代码

1. **初始化设备**。 `GdnPackWorker.init_device()` 调用 `install_packed_forward()`，把容器中 `QwenGatedDeltaNetAttention.forward_cuda` 的两行替换掉。文件里的 `before` 和 `after` 可直接对照。替换仅在当前进程生效。
2. **加载权重**。 `load_model()` 先交给 vLLM 加载原始权重，再调用 `pack_model_weights()`。沿第 0 维把两个矩阵拼起来，原来的两个参数指向拼接矩阵的切片，共享存储。每层只拼一次。
3. **执行前向**。同一份输入只做一次 `linear`，再沿最后一维拆开输出。保留两次 `contiguous()`，与这次实验的实现一致。后续去掉切片复制的实验另算。

|输入投影|权重形状|单 token 输出形状|
|---|---|---|
|QKVZ|16384 × 5120|1 × 16384|
|BA|96 × 5120|1 × 96|
|合并后|16480 × 5120|1 × 16480|

合并前后需要读取的权重总量相同。每层少调用一次矩阵向量乘法，48 层合计少 48 次。这个改动也作用于 prefill。

## 当时的同卡对照

两组均为 ZW810E 3 号卡、单请求、BF16、TP=1、图执行、Triton Attention。8 个提示各生成 256 个 token，测速和采集分开发请求。

|记录|每步 GEMV|每步 kernel|中位速度|四步 trace|
|---|---:|---:|---:|---|
|[原始两次投影](../round2/results/triton-d.json)|305|884|38.955 tok/s|[triton-d](../round2/results/triton-d.trace.json.gz)|
|[合并一次投影](../round2/results/pack-d.json)|257|836|39.206 tok/s|[pack-d](../round2/results/pack-d.trace.json.gz)|

合并后速度提升 **0.644%**，8 对请求均更快。16 道短题的答案相同，8 条完整生成序列中有 1 条逐 token 相同。矩阵形状变化可能影响 BF16 计算的舍入。

在本目录可用 Python 3.11 以上版本离线复核既有记录。

```bash
python3 ../round2/verify.py triton-d pack-d
```

## 独立启动

[serve.sh](serve.sh) 只保留两种模式。原始实验的采集入口 [ops_worker.py](../ops_worker.py) 也调用本目录的两个函数。独立入口直接继承 vLLM Worker，不加载采集和重放逻辑。

在当前容器中设置本地模型路径和空闲卡号。一次启动一个服务，停止后再切换。

```bash
export MODEL=/path/to/Qwen3.8-27B
export CUDA_VISIBLE_DEVICES=3 PORT=18603
bash serve.sh pack
# 对照组
# bash serve.sh baseline
```

仅适用于当前 vLLM SAIL 版本和上述单卡固定权重模型。两个模式各自使用独立的编译缓存，避免复用另一组的计算图。服务监听 127.0.0.1，模型名为 window-demo。
