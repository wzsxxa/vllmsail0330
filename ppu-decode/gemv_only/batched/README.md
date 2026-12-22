# 固定权重尺寸，支持运行时输入行数的 BF16 投影

[单请求性能、40 组随机矩阵和 GSM8K 结果](results/b1/README.md)

**单请求是测速方式。** [投影代码](../gemv_adapter/kernels.py) 只接收输入、权重和输出张量，不获取请求数、并发上限或调度器状态。两个服务都允许多条序列，默认 `MAX_SEQS=16`。测试客户端在上一条请求结束后才发送下一条。

[实验 Worker](worker.py) 和[独立 Worker](../gemv_adapter/worker.py) 都调用同一个 [install()](../gemv_adapter/patch.py)。实验 Worker 额外支持按需采集 trace。

## 计算方法

输入 `X[M,K]`、权重 `W[N,K]`，计算 `Y = X @ W.T`。N、K 由 [四种实际投影](../gemv_adapter/shapes.py) 决定。M 表示实际传入线性层的行数，可能来自同一请求中的多个 token，也可能来自多个请求，还可能包含图执行的补齐行。同一组权重按不同的 M 复用。旧版只处理一行输入的结果单独[归档](../results/fa1/README.md)。

- M 为 1 或 2 时，`_rows_mv` 把权重的一行读入，计算一个小块中每行输入的点积。按 1024 列展开、FP32 归约，再转回 BF16。按形状交错分配输出行，权重物理布局不变。
- M 至少为 3 时，`_rows_mm` 使用 `tl.dot` 做分块矩阵乘法，一次处理多行输入和多个输出列，FP32 累加。M 方向的尾块按掩码读取和写入。分块配置适用于表中四种 K、N，其他权重形状、非 BF16 和带偏置的投影继续使用原实现。

在原版 FA3 上单独替换 16 个全注意力 QKV、64 个注意力输出、64 个 MLP gate/up 和 64 个 MLP down。未改动 GDN 输入投影、RMSNorm、SwiGLU 或词表投影。单行投影是 GEMV，多行投影是 GEMM。按实际矩阵尺寸选实现，不要求调用者限制并发。

## 复现

在本目录设置模型路径和空闲卡。每次使用新的运行名。

```bash
export MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=3 PORT=18603
bash run_fa.sh b2
python micro.py
python verify_run.py b2 --export
```

单独启动服务用 `bash serve.sh baseline` 或 `bash serve.sh gemv`。在本目录执行 `python verify_run.py b1` 可离线核对逐题数字和精简 trace。

- [单请求测速](bench.py) 同卡依次启动两组服务。预热后，用 [8 条固定提示](../../round2/prompts.py) 各生成 256 token。按首末 token 到达时间差计算 255 个间隔的速度，取中位数。独立请求记录连续 4 步 decode，核实调度器每步只调度一个 token。测速不启用 profiler。
- [微测](micro.py) 为每种投影构造 8 份独立的随机 BF16 权重，比较原生 linear 和服务调用的同一个 `launch`。覆盖 M = 1、2、3、4、8、16、17、32、65、127，包含路径切换和非整块输入。每个矩阵均匀抽 32 行用 CPU FP64 复算。只对 M=1 做图重放计时，相对 L2 为差值向量范数与参考向量范数之比。
- [GSM8K](../../gdn_pack/gsm8k.py) 采用相同的测试集前 20 题、零样例、关闭 thinking、贪心、正常 EOS，最多生成 1024 个 token。只读末行 `####` 后的数值，格式不符计错。输入按 token 哈希逐题核对。

微测多行覆盖数值正确性，不能据此推断多并发下的吞吐收益。
