# Qwen3.8-27B 单卡单请求 Decode 第二轮

环境同 [上一轮](../README.md)。使用 ZW810E、BF16、TP=1、图执行、最大上下文 2048、关闭前缀缓存，未启用 MTP 或量化。每个服务只使用一张卡。不同卡各自独立测试，速度增幅只做同卡比较。所有改动仅在测试进程中生效。

## 首批结果

|设备|实验|tok/s 中位数|相对同卡对照|每步 kernel|原版固定前缀的首选 token 一致数|
|---|---|---:|---:|---:|---:|
|3|base-d，默认 FlashAttention|38.607|对照|900|477/477|
|3|triton-d，Triton Attention|38.955|+0.90%|884|474/477|
|3|pack-d，再合并投影|39.206|+1.55%|836|475/477|
|3|leanpack-j，再融合 GDN 准备操作|39.399|+2.05%|740|475/477|
|4|triton-f|38.743|对照|884|474/477|
|4|lean-f，Triton 加 GDN 优化|39.031|+0.74%|740|474/477|
|4|leanpack-f|39.194|+1.16%|740|475/477|
|2|triton-e|38.706|对照|884|474/477|
|2|static-e，单 token 特化|36.632|−5.36%|725|475/477|
|2|staticmm-e，特化且保留厂商 GEMV|39.117|+1.06%|837|475/477|

3 号卡另一次测得 base-a 38.605，triton-a 38.940。首批各实验的 16 道短题均为 13 分。短题仅能检查明显退化。更换注意力或拼接投影可能改变舍入结果，长回答不能保证逐 token 一致。3 号卡 leanpack-j 对 base-d 的 8 组都更快，2 组长回答完全相同。

单独看 GDN 优化，4 号卡 lean-f 对 triton-f 以及 3 号卡 leanpack-j 对 pack-d，各自 8 组长回答、16 道短题和三段重放的全词表 logits 文件均完全相同。结果仅代表这些输入。

## 测量

- [prompts.py](prompts.py) 包含 8 个中英文问题和 16 道有确定答案的短题。使用当前模型的聊天模板，关闭思考，温度为零。长回答输入有 42–48 个 token，生成 256 个 token。计时用本机 SSE 首尾 token 间 255 个间隔，不含首 token 等待，保存是否提前遇到 EOS。一次服务先预热 64 个 token，随后 8 个请求串行执行。短题正常停止，去除首尾空白后精确匹配。
- 另发一个请求采集 prefill 和第 128–131 步 Decode，测速不含采集请求。results 中的精简 trace 保留四步设备时间、网格和 kernel 名称，可用 Perfetto 打开。
- [replay_worker.py](replay_worker.py) 只在单独的诊断请求中拦截 V2 sampler。对第 1、4、7 个问题固定使用 base-a 实际生成的前 160 个 token，在强制写入输出 ID 之前保存全词表 logits，客户端检查收到的 ID 和目标逐个相同。以 base-d 的 logits 为参考，排除各自 prefill 的首个预测，共 477 个 Decode 位置。以 FP64 计算 KL(原版 || 候选)、首选 ID 一致数和指定 token 的平均负对数似然差，单位为 nat。原始 .npy 只保留在本地。仓库保存摘要和三个文件的 SHA256。
- 所有模式关闭 AOT 复用、隔离各模式的 vLLM 缓存。相同模式的复测会复用自己的缓存。基础方案由进程启动时绑定，未改容器安装目录。

## 实现

1. triton 只添加 `--attention-backend TRITON_ATTN`。pack 在此基础上复用 [独立的 GDN 投影合并实现](../gdn_pack/worker.py)，把 48 层的 QKVZ 和 BA 投影拼接。当前只支持固定权重。
2. lean 将 BA 的连续化推迟到 GDN 内部，单行直接使用视图。把输出缓冲区初始化合入 [四点因果卷积](conv.py)，并复用 [PLA 索引缓存](../../ppu-arange/cache_worker.py)。每个槽位保留原有清零语义，其他路径在调用原实现前清零。prefill 和回退路径均不依赖未初始化内存。leanpack 同时合并投影。leanfa 保留默认 FlashAttention。
3. static 添加 `--compilation-config '{"compile_sizes":[1]}'`。当前版本单 token M-RoPE 视图首维步幅 2049 与编译图要求的 1 冲突，[专用 Worker](static_worker.py) 保留一个固定地址的连续缓冲区。默认特化将主干 GEMV 改写成 Triton 归约，虽减少 kernel，耗时却上升。staticmm 关闭坐标下降调优和最大自动调优，trace 确认每步保留 305 个厂商 GEMV。
4. [注意力扫描](sweep.py) 使用随机 BF16、页长 784、打乱页表，扫描 144 组分段数、tile、主 kernel 和归并 kernel 的 warp 数。每个 rows 值分别为微秒和相对 FP32 的 L2 误差。前 5 个短上下文的平均最佳值与原生仅相差约 0.16 µs/层，未部署该参数。卷积微测覆盖两种存储布局、空槽、连续状态更新与 32 组 launch 参数。归一化微测对比 FP32 表达式，记录转回 BF16 后不同的元素数。

## 复核和复现

在本目录使用 Python 3.11 或更新版本复核已发布的统计和每步 kernel 数，不需要设备。两参数时以第一个为基线。

```bash
python3 verify.py
python3 verify.py base-d triton-d pack-d leanpack-j
python3 verify.py triton-f lean-f leanpack-f
```

容器内实测需要当前 vLLM SAIL 环境、同仓库的 ppu-arange、ppu-profiler 和上一轮代码。选择空闲卡，按顺序执行。首次运行前检查 .local 中无同名记录。每个重放服务会额外写约 477 MB 的临时数据。若只测速，不设置 REPLAY 即可。

```bash
export MODEL=/path/to/Qwen3.8-27B
export CUDA_VISIBLE_DEVICES=3 PORT=18603
bash run.sh base-a triton-a
export REPLAY=base-d
bash run.sh base-d triton-d pack-d leanpack-j
python collect.py base-a triton-a base-d triton-d pack-d leanpack-j
# 也可以单独开一个服务，不启动客户端
unset REPLAY
bash serve.sh lean-manual
```

每个模式名后可用连字符加一个唯一标签，例如 triton-next。独立微测使用 `python sweep.py`、`python check_conv.py`、`python check_norm.py`。原始日志有厂商诊断输出，JSON 行分别以 {"spec"、{"ds"、{"kind" 开头。

## 仅优化 GDN 的交叉验证

在 4 号卡按 base-g → leanfa-g → leanfa-h → base-h 的顺序各自重启。保留原版 FlashAttention 和全部 305 次厂商 GEMV。GDN 的每层 3 次独立操作被消除，分别是 BA 整理、输出初始化和 PLA 索引生成，总 kernel 数从 900 降到 756。第一轮为 38.405 → 38.689 tok/s，第二轮为 38.400 → 38.672 tok/s，增幅分别为 0.738% 和 0.710%。每轮 8 个输入全部更快，全部生成 ID、短题答案和三个重放文件的 SHA256 一致。4 号卡与 3 号卡上的 lean 对 Triton 基线也分别快了 0.74% 和 0.77%，同样没有检测出输出差异。

```bash
python3 verify.py base-g leanfa-g
python3 verify.py base-h leanfa-h
python3 verify.py triton-j lean-j
# 从本目录启动 GDN 优化版，服务默认只监听本机
export MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=3 PORT=18603
bash serve.sh leanfa-manual
```

模式名中 view 保留合并投影的切片视图，消除 48 次 clone，fixed 启用保留厂商 GEMV 的特化图，norm 使用 [自写残差 RMSNorm 和门控 RMSNorm](norm.py)。2 号卡 norm-e 对 triton-e 从 38.706 提升到 39.041 tok/s，含 GDN 和投影融合的 leanpacknorm-e 达 39.530 tok/s。以上涉及归约顺序变化，不保持逐 token 一致。MLP 和其他组合见 [第三轮](../round3/README.md)。

## 页边界和长输出

[stress.py](stress.py) 测试 1、2、15、16、17、64、512、768、783、784、785、1024、1536、1984 个输入 token，分别固定生成 48 个 token。再串行生成 3 条 1024 token 回答，重试最短输入，验证状态复用。页长为 784。每次均有独立预热，开启 ignore_eos，同时检查生成记录中的停止 ID。长请求 1023 个间隔用于全程速度，每个 256 token 分段单独使用 255 个间隔。下表均为 3 个请求的中位数，设备为 4 号卡。

|模式|全程 tok/s|1–256|257–512|513–768|769–1024|与原版完整 ID 相同|
|---|---:|---:|---:|---:|---:|---:|
|base-long|38.292|38.358|38.351|38.254|38.193|对照|
|leanfa-long|38.618|38.667|38.678|38.606|38.528|18/18|
|leanpackviewnormglumv-long|40.395|40.498|40.419|40.367|40.313|8/18|

这三组的长请求都没有提前出现 EOS。保守方案提高了 0.85%，第三轮组合提高了 5.49%，后者的三条长回答均与原版有差异。所有原始输出 ID 和逐 token SSE 时间见 [results/stress](results/stress)。

```bash
python3 check_stress.py base-long leanfa-long leanpackviewnormglumv-long
# 在独立的空闲卡复测
export MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=4 PORT=18604
STRESS=1 bash run.sh base-retest leanfa-retest
python3 check_stress.py --collect-device "$CUDA_VISIBLE_DEVICES" base-retest leanfa-retest
```

## 新增 64 道独立短题

[heldout.py](heldout.py) 生成 16 道算术、16 道 Python、16 道格式转换和 16 道检索题。目标用确定性代码生成，按去掉首尾空白的字符串精确匹配。最长检索输入 1517 token，上限 24 个生成 token，正常遇到 EOS 即停止。这套检查适合定位差异，各组有重复模板，不能用这个分数推断通用模型能力。

4 号卡原版 base-q 和保守方案 leanfa-q 各 41/64，所有答案相同。leanpackviewnormglumvfixed-q 有一道 Python 题从 42 变成 48，得 40/64。另一种候选 leanpackviewnormglumvwideheadtilefixed-o 得 42/64，有两道答案变化。题目和参考答案在代码中，输出见 [逐题记录](results/heldout)。

```bash
python3 heldout.py base-q leanfa-q leanpackviewnormglumvfixed-q
# 只测这 64 道题，使用新标签，在容器中执行
export MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=4 PORT=18604
HELDOUT=only bash run.sh base-check leanfa-check
python3 heldout.py base-check leanfa-check
```

将 HELDOUT 设为 1 可以在原有测速和诊断结束后复用同一个服务执行题目。这个脚本会把答案直接写到 results/heldout，禁止覆盖同名文件。

## 正常服务入口复测

[LIVE=1](run.sh) 使用 [launch.sh](../launch.sh)，不加载测试工具的采集和重放逻辑。实际运行的算子组合记录在每条结果的 mode 中。使用 [live.py](live.py) 的另一批 8 个中英文提示，分别生成 512 个 token，计算首尾间 511 个 token 间隔的速度。记录输入输出 ID、逐 token SSE 时间和首次 EOS。4 号卡按原版、速度版、第一版保守方案的顺序重新启动。

|记录|实际模式|tok/s|相对 baseline-l1|8 条回答逐 token 一致|
|---|---|---:|---:|---:|
|baseline-l1|base|38.356|对照|8/8|
|fast-l1|leanpackviewnormglumvwidehead|40.589|+5.82%|0/8|
|conservative-l1|leanfa|38.663|+0.80%|8/8|

以上 24 条没有提前出现 EOS。速度版每条都更快，单条增幅 5.54%–6.17%，中位每 token 耗时从 26.072 降到 24.638 ms。独立短题仍为 41/64，有三道答案变化，包含一道由错变对以及一道由对变错。当前 conservative 在 leanfa 上加入只替换注意力后归一化及每组两行门控归一化，另行测量。

```bash
python3 live.py baseline-l1 fast-l1 conservative-l1
python3 heldout.py baseline-l1 fast-l1 conservative-l1
# 容器内复现，执行前设置 MODEL、CUDA_VISIBLE_DEVICES 和 PORT
LIVE=1 HELDOUT=1 bash run.sh baseline-fresh fast-fresh conservative-fresh
python3 live.py baseline-fresh fast-fresh conservative-fresh
python3 heldout.py baseline-fresh fast-fresh conservative-fresh
```

## 尽量保留原版数值的 RMSNorm

当前编译图把注意力后的残差加法再次用于下一层输入归一化。直接在每个自写 kernel 后写 BF16 会引入额外的舍入。carry 将中间残差存为 FP32，跨层仍用 BF16。paired 进一步使用同样大小的 2048 列归约块。随机输入能对齐，真实激活仍有差异。不能仅通过随机测试宣称数值完全相同。

post 只替换注意力后的 64 次归一化。让编译器继续处理残差表达式和下一层归一化，避免改动两次加法的融合。regate 使用与原版一致的门控表达式，每组 4 行，regatetwo 改成 2 行。首次运行使用 5 号卡，保留原版 FlashAttention、GDN 递推和 305 次厂商 GEMV。

|模式|tok/s|相对 base-pp|与原版的 3 份全词表重放哈希|
|---|---:|---:|---:|
|base-pp|38.337|对照|相同|
|leanfa-pp|38.581|+0.64%|相同|
|leanfapost-c|38.662|+0.85%|相同|
|leanfapostregatetwo-c|38.784|+1.17%|相同|

最后一组的 8 条长回答、16 道短题和额外 64 道题输出与原版均一致。另测了厂商 PLA 的 32/4/4/1 组合，单独测试较快，进服务后与 leanfa 相比两次分别为 −0.087% 和 −0.010%，没有采用。

```bash
python3 verify.py base-pp leanfa-pp leanfapost-c leanfapostregatetwo-c
python3 verify.py base-w leanfapaired-a leanfaregate-a leanfaregatetwo-b
python3 heldout.py base-pp leanfapostregatetwo-c
```
