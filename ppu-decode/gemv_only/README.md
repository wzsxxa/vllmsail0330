# 单独替换 Qwen3.8-27B 的 BF16 GEMV

当前版本支持动态输入行数。单请求仅用于测速。

- [GEMV 优化源码](gemv_adapter/README.md) 包含独立 Worker、线性层替换逻辑、Triton kernel 和权重形状表。
- [实验与验证](batched/README.md) 包含带采集功能的 Worker、随机矩阵测试、GSM8K 和[已有结果](batched/results/b1/README.md)。下方脚本使用实验入口，和独立 Worker 共用同一份优化代码。

```bash
export MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=3 PORT=18603
bash serve.sh gemv
```

## 单行旧版归档

以下记录为最早的单行复测，供对照和解释原理使用。[旧版逐题记录和 trace](results/fa1/README.md) 可在本目录用 `python report.py fa1` 离线复核。

只复测历史实验中 [208 次投影替换](../round3/README.md#自写投影叠加效果) 这一步。两组均为 ZW810E 单卡、TP=1、单请求、BF16、图执行、FlashAttention 3、关闭前缀缓存。不启用 MTP 或量化，保留原始 RMSNorm、GDN 递推、卷积和 SwiGLU。两组使用同一套采集逻辑，端到端测速期间不开 profiler。

## 为什么可以固定形状

线性层计算 `Y = X @ W.T`。权重 W 的形状为 `[N, K]`，输入 X 为 `[M, K]`。N 和 K 由网络结构和张量并行切分决定。单请求每步只调度一个新 token 时 M 为 1，所以这一层每次计算相同尺寸的矩阵向量乘法。输入值会变，各层的权重值也各不相同。编译器只需提前知道尺寸，运行时仍然读取这些数值。

下表是本次 Qwen3.8-27B 在 vLLM 内的实际形状。checkpoint 分开存放的线性层在 vLLM 加载后可能共享一次投影。例如 gate、up 各为 17408 × 5120，运行时沿输出维拼成 34816 × 5120。全注意力的 q、k、v 输出宽度分别为 12288、1024、1024。

|投影|权重 N × K|单 token 输出|次数/步|行分组数|
|---|---:|---:|---:|---:|
|全注意力 QKV（含输出门）|14336 × 5120|1 × 14336|16|128|
|注意力输出，含 GDN 输出|5120 × 6144|1 × 5120|64|128|
|MLP gate/up|34816 × 5120|1 × 34816|64|64|
|MLP down|5120 × 17408|1 × 5120|64|256|

每步另有 48 次 GDN QKVZ、48 次 GDN BA、1 次词表投影继续使用厂商 GEMV。多 token 请求走原生 linear。只有符合形状、数据类型、连续布局和无偏置等条件的单行输入才调用手写 kernel。

## 代码和收益来源

1. [legacy_worker.py](legacy_worker.py) 仅在实验组执行 [install("mv")](../round3/projections.py#L6)。这个模式只替换未量化线性层的相应调用。
2. [candidate](../round3/swizzle.py#L30) 启动 [Triton _mv](../round3/memory.py#L20)。每个 program 处理一行，使用 8 个 warp。每次加载 1024 列，BF16 输入转为 FP32 累加，再沿列归约并写回 BF16。例如 K=5120 时展开为 5 段，K=17408 时展开为 17 段，均无尾块。
3. 根据矩阵形状选择行分组数 P。编号为 p 的 program 计算第 `(p % P) * (N // P) + p // P` 行，写回该行对应的输出位置。例如 gate/up 对应的首几个 program 处理 0、544、1088、1632 行。权重物理布局保持不变。这个映射会改变并发读取的地址分布，实际执行次序由硬件调度。
4. 单 token 时大矩阵的每个权重只用于一次乘加。优化尝试通过固定分块、并行归约和交错取行提高读取与计算效率。权重总量和点积数量不变。微测额外运行同一手写 kernel 的顺序取行版本，帮助区分交错取行的贡献。服务只做原版和手写版两组对照。

## 复现历史单行实验

在本目录使用当前镜像的 Python 环境，选择同一张空闲卡。运行名每次换一个，例如 `fa2`。

```bash
export MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=3 PORT=18603
bash legacy_run_fa.sh fa2
python legacy_micro.py
python report.py fa2 --export
```

单独启动服务可用 `bash legacy_serve.sh baseline` 或 `bash legacy_serve.sh gemv`。两组缓存分开，服务只监听本机。数据集、日志和原始回答留在本地 `.local/`。

- [服务测速](legacy_bench.py) 先预热 64 token，使用相同的 [8 条提示](../round2/prompts.py) 各生成 256 token，按 255 个间隔除以首末 token 到达时间差计算速度，取 8 个速度的中位数。单独发请求采集 decode 第 128–131 步。
- [算子微测](legacy_micro.py) 对每种形状生成 8 份 BF16 权重，每份 16 个随机单 token 输入。全量比较厂商 linear 与手写输出，每个矩阵再均匀抽 32 行用 CPU FP64 复算。相对 L2 为差值向量范数除以参考向量范数。计时对 8 个矩阵轮流执行，排除编译。原生、顺序取行、交错取行按正反两个次序测量，各取 14 个样本的中位数，每个样本为 6 轮图重放的单次平均耗时。
- [GSM8K](../gdn_pack/gsm8k.py) 固定 [官方测试集](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl) 前 20 题，校验文件 SHA-256，零样例、关闭 thinking、贪心生成、正常 EOS，最多生成 1024 token。末行 `####` 后的数值精确匹配，未解析计错。只复用数据和评分函数。
- [结果复核](report.py) 在每个采集步按层序和 grid 核对 305 次投影，区分 grid.x 都为 5120 的输出投影与下投影。另核对 FA、原版 RMSNorm、分开的 GDN 输入投影和相同的题目输入。精简 trace 保留设备 kernel 名、时间和启动配置，支持离线复算。
