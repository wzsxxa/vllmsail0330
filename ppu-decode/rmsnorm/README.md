# Qwen3.8-27B 单独替换两个 RMSNorm kernel

[实测结果和四步 trace](results/fa1/README.md) 可在本目录用 `python report.py fa1` 离线复核。

对照组与实验组都在单张 ZW810E 上运行原权重，TP=1、BF16、图执行、FlashAttention 3、单请求，关闭前缀缓存。仅实验组在 [Worker 初始化](worker.py) 时调用 [原有的手写实现](../round2/norm.py#L66)，使用完整替换版本（`match=False`）。不合并 QKVZ 和 BA，也不修改 GDN 递推、卷积、MLP 或其他投影。

## 对照代码

|计算位置|原版 Inductor 生成的 Triton|手写 Triton|
|---|---|---|
|注意力后归一化|[post.py](generated/post.py#L18)|[_residual_rms](../round2/norm.py#L9)|
|下一层输入或末尾归一化|[next_input.py](generated/next_input.py#L18)|[_residual_rms](../round2/norm.py#L9)|
|GDN 输出归一化和 SiLU 门控|[gate.py](generated/gate.py#L18)|[_gate_rms](../round2/norm.py#L36)|

原版代码来自本次基线的编译缓存。导出时逐份核对源码确实包含在基线服务加载的编译产物中。服务正常编译模型，只有独立微观测试直接调用 `generated/` 下的副本。在其他版本上生成的函数、参数和命名可能不同。

原版的两次残差归一化有不同的输入。第一处计算 `x + r` 并输出归一化结果。第二处可重新读取同一对输入，按 FP32 计算 `m + (x + r)`。手写版的第一处同时保存 BF16 残差，第二处计算 `m + BF16(x + r)`。这一差别可能影响后续生成。门控计算保持每个 head 独立，每个手写 Triton program 处理 128 个元素。

## 复现

在本目录中使用当前容器的 Python 环境，设置本地模型路径和一张空闲卡。每次服务实验使用新的运行名，例如 `fa2`。

```bash
export MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=3 PORT=18603
bash run_fa.sh fa2
python micro.py
python report.py fa2 --export
```

只看服务可单独运行 `bash serve.sh baseline` 或 `bash serve.sh norm`。服务仅监听本机，模型名为 `window-demo`。两组使用相同的 [窗口采集 Worker](../../ppu-profiler/window_worker.py)，只在收到单独的采集指令时启用 profiler。

- [测速与答题](bench.py) 先预热 64 token，对 [8 个固定提示](../round2/prompts.py) 分别生成 256 token，按 255 个间隔除以首末 token 到达时间差计算速度，报告中位数。单独发请求采集 decode 第 128–131 步，检查两组每步都有 305 次 GEMV，QKVZ 和 BA 的 grid.x 分别为 8192、96，各出现 48 次。
- [宏观评分](../gdn_pack/gsm8k.py) 沿用上次的提示和规则，仅取 [GSM8K 官方测试集](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl) 第 1–20 题，原始顺序、零样例、关闭 thinking、temperature 为 0，正常 EOS，最多生成 1024 token。只比较最后一行 `####` 后的数值，未解析计错。该模块只提供数据和评分函数。
- [随机输入](micro.py) 使用 256 组 BF16 单 token 激活和固定随机权重。两条路径都接收相同的模拟 MLP 输出，隔离中间残差的影响。门控输入 z 保留未合并投影的 16384 行跨度。直接比较两组 BF16 输出，另以 CPU FP64 公式交叉核对。相对 L2 误差定义为差值向量的 L2 范数除以参考向量的 L2 范数。单算子计时沿用 [图重放方法](../round2/check_norm.py#L7)，每次记录 768 次调用的均值，取 7 次的中位数。残差计时单位是一对连续调用。
- [离线复核](report.py) 读取已导出的逐题数字、请求时间与精简 trace，无需 PPU。原始模型回答、完整日志、缓存与数据集留在本机 `.local/`。
