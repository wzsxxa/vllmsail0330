# INT4 多路吞吐优化

三个版本都使用 G32、输入通道缩放和三轮加权尺度重估。两版融合实现只重排 INT4 码值及其 scale，保持原有量化参数和 BF16 输入精度。

| `--variants` | 投影实现 |
| --- | --- |
| `fit4` | 原版 Triton 实现。多行小批次在算子内将分组权重恢复成 BF16 后参与矩阵乘法 |
| `first4` | 首版融合实现。加载时按 16 个输出通道和 32 个输入通道重排，解码时先算组内点积，再乘组内 scale |
| `fast4` | 调优版。沿用首版的数据布局，按投影形状和输入行数调整每个 warp 处理的 tile 数及 K 维分片数 |

## 运行

使用 Qwen3.8-27B 的本地 BF16 分片检查点、单张真武 810E 和配套的 Python 3.12、PyTorch 2.13、Triton 3.7、vLLM 与 vLLM SAIL 0.33、safetensors。TP=1，KV Cache 保持 BF16。融合实现需要 PPU SDK 2.2.1 的 `nvcc` 及 `hggc_mma.h`。

在本目录执行。`MODEL` 指向包含配置和分片索引的模型目录，`CARD` 为已分配的空闲卡号，`OUT` 为尚未创建的新目录。默认使用本机端口 28609，可用 `--port` 更改。

```bash
python run.py --model "$MODEL" --card "$CARD" --output "$OUT"
```

默认依次测量 BF16、`fit4`、`first4` 和 `fast4`。`decode` 固定输入和输出各 128 token，分别测量 1、4、8 路并发。每档预热 1 轮，取 5 轮正式吞吐的中位数。`$OUT/<版本>/summary.json` 给出相对同卡 BF16 的吞吐变化 `gain`，以及 TTFT、TPOT。

首次运行时自动用 8 条合成输入生成校准统计。若已完成同一检查点的 INT4 精度实验，可附加 `--calibration "$PREVIOUS/calibration"` 复用 `aware.jsonl`、`calibration.safetensors` 和 `calibration.sha256`。同时核对两版融合实现的 C-Eval 得分，可附加 `--variants first4 fast4 --tests decode ceval --ceval "$CE"`，`CE` 为合并的验证集 JSON。

## 代码与算子核查

1. [worker.py](int4_lab/worker.py) 在模型加载后调用 [weights.py](int4_lab/weights.py)。三个版本共用 [refit4.py](int4_lab/refit4.py) 生成的码值和尺度。原版投影在 [lowbit.py](int4_lab/lowbit.py)。
2. [fast.py](int4_lab/fast.py) 中的 `repack` 负责重排。`FIRST_SPLITS` 和 `TUNED_SPLITS` 分别保存首版和调优版的分片参数。两版都按投影输入矩阵的实际行数派发，单行走专用路径，2 至 8 行和 9 至 16 行分别使用不同分块，超过 16 行展开权重后调用 BF16 线性层。
3. [device.py](int4_lab/device.py) 在输出目录中分别编译两版 [decode.cu](int4_lab/decode.cu)。`INT4_FIRST` 选择首版的 `groupdot` 启动参数。两个版本单独启动服务，各自加载对应的动态库。

以下检查可独立运行，不需要模型文件。前两条用随机权重检查重排、尺度、计算误差和回退路径。第三条轮换六份权重，遍历 240 组参数，向标准输出写入 `N K M tile数 split数 耗时(微秒)`。这些设备计时与服务吞吐分别计量。

```bash
python check_decode.py --card "$CARD" --variant first4
python check_decode.py --card "$CARD" --variant fast4
python sweep.py --card "$CARD"
```
