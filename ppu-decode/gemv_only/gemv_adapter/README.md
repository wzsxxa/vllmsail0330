# Qwen3.8-27B 的 GEMV 优化

这个目录包含单卡 BF16 投影的完整接入代码。只看优化实现时，按下面的调用顺序读即可。

1. [worker.py](worker.py) 中的 `GemvWorker` 继承 vLLM 的 `Worker`。先调用原来的 `init_device()`，再执行一次 `install()`。模型加载和执行仍由父类负责。
2. [patch.py](patch.py) 保存 `UnquantizedLinearMethod.apply`，然后在当前 Worker 进程中替换这个方法。只有输入和权重都是 BF16、权重连续、无偏置且权重形状命中[形状表](shapes.py)时，才调用自定义算子 `projection_lab::project_rows`。其余调用走原方法。匹配只看这些条件，不区分层名或模型名。
3. [kernels.py](kernels.py) 的 `launch()` 计算 `Y = X @ W.T`。输入展平为 `X[M,K]`，权重为 `W[N,K]`。M 取自实际张量，可以包含多个请求或图执行的补齐行。prefill 和 decode 都适用。

| 输入行数 M | 计算方式 |
| --- | --- |
| 1 或 2 | `_rows_mv` 中一个 program 读取一行权重，为每个输入行各算一个点积，沿 K 维做 FP32 归约。 |
| 至少 3 | `_rows_mm` 用 `tl.dot` 分块计算多行、多列，FP32 累加，对末尾不足一块的输入行加掩码。 |

想看交错取行，直接看 `_rows_mv` 开头的 `n = (p % GROUP) * (N // GROUP) + p // GROUP`。例如 gate/up 的 N 为 34816，GROUP 为 64，编号为 0、1、2、3 的 program 分别读第 0、544、1088、1632 行权重，并写回对应输出列。权重存储布局不变，硬件决定 program 的实际执行顺序。

## 独立接入

在已安装对应 vLLM SAIL 和 Triton 的容器里，把 `gemv_adapter` 的父目录加入 `PYTHONPATH`。以下命令从仓库根目录执行，需事先设置模型路径 `MODEL` 和单卡编号 `CUDA_VISIBLE_DEVICES`。

```bash
export PYTHONPATH="$PWD/ppu-decode/gemv_only${PYTHONPATH:+:$PYTHONPATH}"
VLLM_USE_AOT_COMPILE=0 vllm serve "${MODEL:?}" \
  --worker-cls gemv_adapter.worker.GemvWorker \
  --dtype bfloat16 --tensor-parallel-size 1 --attention-backend FLASH_ATTN \
  --language-model-only --max-model-len 2048 --max-num-seqs 16 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.80
```

去掉 `--worker-cls gemv_adapter.worker.GemvWorker` 并重新启动服务即可恢复默认 Worker。这个包不依赖实验目录，也不安装 RMSNorm 或 GDN 投影合并优化。

[原实验](../batched/README.md) 的 Worker 额外支持采集 trace。可分别查看[随机矩阵测试](../batched/micro.py)、[端到端测速和 GSM8K](../batched/bench.py) 及[历史结果](../batched/results/b1/README.md)。
