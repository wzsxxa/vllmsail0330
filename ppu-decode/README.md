# Qwen3.8-27B 单卡单请求 Decode 算子实验

**[本轮实验总结](RESULTS.md) · [全部 88 组真实请求测速索引](runs.csv)**

环境为 ZW810E、vLLM 0.33.0 / SAIL 0.33.0 PPU 2.2.1，Torch 2.13.0 / Triton 3.7.0 PPU 2.2.0。BF16，TP=1，图执行，关闭前缀缓存，不启用 MTP 或量化。每个服务只用一张卡。不同卡的结果分开比较。

## 单项实验

- [合并 GDN 的 QKVZ 和 BA 输入投影](gdn_pack/) 包含独立的 Worker、启动命令和原始对照记录。

## 最新实验入口

[第二轮](round2/README.md) 使用真实提示词、短题、固定历史重放和 1024 token 长请求。[第三轮](round3/README.md) 包含自写 BF16 投影、SwiGLU 和实机 trace。下方保留第一轮合成输入实验。

单卡固定权重，限当前版本的 Qwen3.8-27B，模型配置中的架构名为 Qwen3_5ForConditionalGeneration。启动前选择空闲卡。默认只监听 127.0.0.1，API 模型名为 window-demo，最大上下文 2048，单请求，关闭前缀缓存。参数检查仅检查模型配置、权重分片文件和命令是否可用。每次启动一个服务，停止后即可切换。

```bash
export MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=3 PORT=18603
bash launch.sh fast --check
bash launch.sh fast
# 切换为保守版或原版
# bash launch.sh conservative
# bash launch.sh baseline
```

fast 会改变部分浮点计算的舍入顺序，长回答可能分叉。conservative 保留 FlashAttention 和全部厂商 GEMV，启用 GDN 准备操作融合、注意力后的 RMSNorm 和门控 RMSNorm。保守版只在实测输入上确认输出一致。启动入口跳过测试用的采集和强制重放逻辑。所有修改仅对当前进程生效，容器中的安装文件保持原状。

## 第一轮合成输入


|卡|实验|同卡原版 tok/s|实验 tok/s|中位数变化|完整序列一致|
|---|---|---:|---:|---:|---:|
|3|Triton Attention|38.738|39.093|+0.916%|4/5|
|3|Triton Attention 复测|38.719|39.054|+0.866%|4/5|
|2|合并 QKVZ 和 BA|38.543|38.597|+0.139%|4/5|
|2|合并投影复测|38.539|38.614|+0.194%|4/5|
|3|FlashAttention 分块上限 1|38.738|38.745|+0.016%|5/5|
|2|自写输出投影 GEMV|38.543|38.381|−0.421%|4/5|
|3|原版独立缓存重新编译|38.719|38.624|−0.245%|3/5|

合并投影两轮都从每步 305 个 GEMV 降到 257 个，复测总 kernel 数从 900 降到 852。所有配对请求略快，收益小，保留实验代码。首轮自写 GEMV 每组都更慢。分块设置的效果小于请求间波动。未测试组合收益，不能直接相加。

3 号卡的 fresh 对照关闭 AOT 复用、单独编译原版，仍为 900 个 kernel。它的第 1、5 组与原版缓存不同，其中第 5 组与 Triton 复测完全一致。序列分叉不能单独归因于某个算子。0.245% 的速度变化也提示编译方式和轮次可能影响测量，2 号卡的合并投影收益不足以排除这些影响。

## 第一轮复测方案

沿用原版 vllm serve 参数，增加 `--attention-backend TRITON_ATTN`。仅切换全注意力后端，模型的 48 层 GDN 仍走 SAIL。移除参数即可回到默认后端。没有修改容器默认设置。

3 号卡的 16 层全注意力，首轮 FlashAttnFwdSm80 与 Combine 每步合计 405.08 µs，Triton 的 unified_attention 与 reduce_segments 为 195.40 µs。复测分别为 399.50 和 193.66 µs。这里只加总这两类 kernel，未包含 KV 写入等开销。两轮无 profiler 的端到端中位数分别节省 0.234 和 0.222 ms/token。首轮采集时 GEMV 总时间也有波动，不能用一个采集窗口的总耗时推算长期速度。

两轮每组都加速。只取输出一致的前四组，8 对请求增幅为 0.66%–0.96%。第 5 组输入在复测中第 96 个输出 token 首次不同，其后直到结尾都不同。合成输入容易进入重复生成，尚未验证真实任务质量或长上下文表现。要求输出完全一致时保留默认设置。

原始统计见 [2 号卡首轮](experiments/base.json)、[2 号卡复测](experiments/base-final.json)、[3 号卡首轮](experiments/base-3.json)、[3 号卡复测](experiments/base-r.json)。运行 `python3 verify.py` 即可用标准库复核速度、序列哈希对比和每步 kernel 数量。

## 复现

使用容器原有虚拟环境，从本目录启动。需要同仓库的 ../ppu-profiler/window_worker.py。选一张空闲卡，端口默认 18528。每个模式都会独立启动和关闭服务，重复时用新的后缀保留 .local 下的记录。

```bash
export MODEL=/path/to/Qwen3.8-27B
export CUDA_VISIBLE_DEVICES=2
mkdir -p .local
python gemv.py > .local/grid.log
python rotate.py > .local/rotate.log
python check.py > .local/check.log
export TRACE=1
bash run.sh base
bash run.sh out
bash run.sh pack-new
python report.py base out pack-new
# 在另一张空闲卡上独立比较，也可继续使用同一张卡
export CUDA_VISIBLE_DEVICES=3
bash run.sh fa
bash run.sh base-3
bash run.sh triton
python report.py base-3 fa triton
```

bench.py 先预热 64 token，再发 5 个串行请求。每个 prompt 为从 1000 + 100i 开始的连续 24 个 ID，i 取 0 到 4，temperature=0，ignore_eos，生成 256 token。以本机 SSE 首尾 token 的时间差计算 255 个间隔，表中速度为 5 次的中位数。JSON 另存逐请求配对增幅和完整输出 ID 序列的 SHA256。合成输入只适合性能回归，不能代表任务质量。

TRACE=1 另发一次请求，采集 prefill 和 Decode 第 128–131 步，测速不含这次请求。report.py 只导出 4 步的设备 kernel 和标注到 experiments/*.json.trace.gz，可用 Perfetto 打开。算子时间为每步 duration 之和，不能直接视为端到端速度。2 号卡首轮 base 未采 trace，可参考同仓库 ../ppu-arange/results/base 的历史记录。

## GEMV 筛选

gemv.py 枚举每个程序处理的行数、分块宽度和 warp 数，FP32 累加，grid.jsonl 为重复读取同一权重的结果。rotate.py 在图内轮换 8 份权重，每个配置取 5 组、每组 80 次调用的均值再取中位数。rotate.jsonl 中 diff 仅检查最后一次输出。check.py 另用 8 份权重各 16 个随机输入，逐元素对照原生 BF16 输出。

5120×6144 输出投影在单权重复用时，原生 mm 为 16.85 µs，最快 Triton 为 14.47 µs。轮换权重后分别为 31.37 和 29.83 µs，微测节省约 4.9%。另四个原始形状轮换时最佳配置只快约 0.5%–1.3%，挑选最小值还会放大收益。用 out 模式验证输出投影能否使整机加速。

## 实验边界

- out 将 64 个单 token、连续 BF16 的 6144→5120 投影替换为 Triton，其他形状沿用原有路径或 F.linear。微测 655360 个元素中有 88 个与原版不同，最大绝对差 1.0。真实 trace 中每步 64 次 _dot，平均每次 32.02 µs。历史原版同窗口约 32.72 µs，跨次采集只能作为参考。
- pack-new 在加载后把每个 GDN 层的 QKVZ 和 BA 权重按行拼接，原参数共享新存储，前向一次投影再切分。也影响 prefill。只支持当前模型结构、固定权重和当前版本，不支持热更新。随机微测 2109440 个元素中有 2 个不同，最大绝对差 0.00390625。
- 两种自定义 Worker 仅在各自进程生效，不改安装目录。首轮 pack 复用了原版 AOT 图，未计入结果。重测使用独立缓存并关闭 AOT 预编译复用，仍执行 torch.compile 和图捕获。编译方式可能影响其他算子。
- fa 设置 flash_attn_max_num_splits_for_cuda_graph=1。每步仍有 16 个 FlashAttnFwdCombine，未观察到合并阶段消失。triton 切换为 TRITON_ATTN。

## 复测方法

原版和候选分别重启，交换运行顺序。fresh 在独立目录重新编译原版，关闭 AOT 复用，不修改模型。服务间等待卡释放，复测使用首次 pack-new 自己的缓存。首次运行时未保存第 5 组 ID 明细，复测额外保存到 .local，仅发布差异位置摘要。

```bash
export TRACE=1 CUDA_VISIBLE_DEVICES=2
OP_CACHE="$PWD/.local/pack-new/cache" bash run.sh pack-r
bash run.sh base-final
python report.py base-final pack-r
export CUDA_VISIBLE_DEVICES=3
bash run.sh triton-r
bash run.sh base-r
bash run.sh fresh
python report.py base-r triton-r fresh
```
