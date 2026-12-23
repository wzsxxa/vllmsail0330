# INT8 多路吞吐优化

比较保留 BF16 输入的 W8A16 与两版自适应实现。多行时，满足校准误差要求的投影按 token 量化输入，以 INT8 做矩阵乘法、INT32 累加，最后乘输入和权重的 scale。其余投影仍用 W8A16。

| `--variants` | 单行 | 多行 |
| --- | --- | --- |
| `w8` | W8A16 点积 | W8A16 |
| `adapt` | 在各输出行的点积内做输入通道逆缩放 | 按投影选 W8A8 或 W8A16 |
| `adapt2` | 每个输入只做一次逆缩放，再执行 W8A16 点积 | 与 `adapt` 相同 |

单行和多行指进入投影的矩阵行数。客户端并发与实际行数由服务调度关联。

## 运行

使用 Qwen3.8-27B 的本地 BF16 分片检查点、单张真武 810E 和配套的 Python 3.12、PyTorch 2.13、Triton 3.7、vLLM 与 vLLM SAIL 0.33、safetensors。TP=1，KV Cache 保持 BF16。

在本目录执行。`MODEL` 指向包含配置和分片索引的模型目录，`CARD` 为已分配的空闲卡号，`OUT` 为尚未创建的新目录。默认使用本机端口 28608，可用 `--port` 更改。

```bash
python run.py --model "$MODEL" --card "$CARD" --output "$OUT"
```

默认依次测量 BF16、`w8`、`adapt` 和 `adapt2`。`decode` 使用 1、4、8 路并发，输入和输出各 128 token。每档预热 1 轮，取 5 轮正式吞吐的中位数。`$OUT/<版本>/summary.json` 给出相对同卡 BF16 的吞吐变化 `gain`，以及 TTFT、TPOT。只跑 `--variants w8` 时无需校准。

## 代码与输出

1. [calib.py](int8_lab/calib.py) 记录各输入通道的峰值。[calibrate.py](int8_lab/calibrate.py) 在 8 条合成输入上比较 6 个缩放指数，前 4 条拟合、后 4 条留出。[smooth.py](int8_lab/smooth.py) 选择 `fit8 + 0.25 × fit16` 最小的指数。该候选的 `fit8` 大于 0.035 时保留 W8A16。`alpha=0` 表示不缩放，仍允许多行 W8A8。
2. [worker.py](int8_lab/worker.py) 在模型加载后调用 [weights.py](int8_lab/weights.py)，逐一核对和量化 256 个物理投影。各版本的 `conversion.json` 记录每个投影的 `alpha` 和多行路径。
3. [adaptive.py](int8_lab/adaptive.py) 按输入行数派发。`_prep` 负责逆缩放和激活量化，[intmm.py](int8_lab/intmm.py) 的 `_imm` 负责整数矩阵乘法和输出缩放。[lowbit.py](int8_lab/lowbit.py) 提供 W8A16 对照及回退路径。

若需复用校准，附加 `--calibration "$PREVIOUS/calibration"`。目录中需包含同一检查点生成的 `smooth.jsonl`、`calibration.safetensors` 和 `calibration.sha256`。若同时核对 C-Eval，可附加 `--tests decode ceval --ceval "$CE"`，`CE` 为合并的验证集 JSON。

另可独立运行 `python check_int8.py --card "$CARD"`。该脚本用五种投影形状、六份轮换权重比较 BF16、W8A16 和不同分块的 W8A8 矩阵乘法，向标准输出逐行写入误差和设备耗时。算子耗时与服务吞吐分别计量。
