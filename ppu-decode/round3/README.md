# ZW810E 的 GEMV 读取顺序与 SwiGLU 融合

这一轮针对单请求的 MLP。所有投影权重仍是 BF16，乘加使用 FP32 累积，不减少词表、参数或层数。服务配置沿用 [第二轮](../round2/README.md)，单次只使用一张卡。端到端的请求记录与精简 trace 均放在 [第二轮结果目录](../round2/results)。

## 首个端到端结果

3 号卡短上下文，8 个中英文提示词，每个生成 256 个 token。每个服务独立启动，预热后串行请求，采集与重放另发请求。

|模式|tok/s 中位数|相对 base-j|kernel/步|固定输入首选 token 与原版一致|
|---|---:|---:|---:|---:|
|base-j|38.587|基线|900|477/477|
|leanpack-j|39.399|+2.10%|740|475/477|
|leanpacknorm-m|39.790|+3.12%|740|474/477|
|leanpacknormglu-m|40.241|+4.29%|676|472/477|

最后两行只差 SwiGLU 融合。每步有 64 个 _swiglu，完整服务中每个平均约 156 µs。最终组合的 16 道短题与原版答案相同。8 条自由长回答均出现分叉。数值变化来自不同投影形状、归约顺序和注意力后端等因素，不能把组合的所有差异归因于该融合。若希望尽可能复现原版，优先用第二轮的 leanfa。

## 代码对应关系

- [memory.py](memory.py) 交替访问 8 个不同的矩阵。read 是顺序读取加局部归约，用于估计这类 kernel 的数据读取速度，不能代表硬件标称带宽。mm 测试原生 GEMV 与不同行尾填充，mv 改变行数、列分块、warp 数、缓存请求、程序到行的映射以及累加器配置。记录 GB/s 时只计算权重有效字节数。
- [swizzle.py](swizzle.py) 为每个程序分配一个输出行。交错访问只是重新排列行的计算顺序，权重不重排。融合版本同时处理 gate 和 up 对应行，按 BF16 边界舍入点积，再以 FP32 计算 SiLU 和乘积，最终写回 BF16。词表大矩阵用两份权重，其余用八份。
- [native.cu](native.cu) 用容器 nvcc 编译。检查 128 位读取、不同线程块形状、行顺序和分组累加。结果保存在 native.jsonl。这个实现仅用于微测，不作为实际服务依赖。
- [mlp.py](mlp.py) 从本地 checkpoint 每四层取一层，共 16 层。随机输入固定，各层独立计算，每层包含两个投影和中间激活。初测有明显时间漂移，追加 [compare_mlp.py](compare_mlp.py) 在每个候选前后插入原版，取两侧基线均值除以候选时间再减一。四轮中位数显示，随机权重微测最快的 16 warp 连续读取融合在实际 MLP 上慢约 0.86%，改用 8 warp、64 组交错读取后快约 1.57%。这类微测只用来筛选候选。
- [projections.py](projections.py) 在测试 Worker 内注册算子。模式中 glu 只替换 MLP 的 gate/up 和中间激活，mv 处理适用的单 token 投影，两者可组合。多 token 的 gate/up 仍用原生线性层和 FP32 激活。编译缓存按模式隔离。只在当前单卡固定权重的 Qwen3.8-27B 环境中测试。

## 复现

```bash
export CUDA_VISIBLE_DEVICES=3 MODEL=/path/to/Qwen3.8-27B
python memory.py
python swizzle.py
bash build.sh && python native.py
python mlp.py
python compare_mlp.py
cd ../round2
python verify.py base-j leanpacknorm-m leanpacknormglu-m
# 测速，重新启动三个服务
bash run.sh base-mytest leanpacknorm-mytest leanpacknormglu-mytest
python collect.py base-mytest leanpacknorm-mytest leanpacknormglu-mytest
python verify.py base-mytest leanpacknorm-mytest leanpacknormglu-mytest
```

如需固定前缀重放，先按 [第二轮](../round2/README.md) 生成本地 base-a 与 base-d 记录，然后为服务设置 REPLAY=base-d。

## 自写投影叠加效果

在 3 号卡使用相同的 8 条真实提示，16 道短题的输出全部与原版相同，均答对 13 道。三个组合的自由长回答都与原版不同。与 base-j 比较时，每组的 8 次配对测速都提高了。

|模式|tok/s 中位数|相对 base-j|kernel/步|自写 GEMV|融合 SwiGLU|厂商 GEMV|
|---|---:|---:|---:|---:|---:|---:|
|leanpacknormmv-m|40.651|+5.35%|740|208|0|49|
|leanpacknormglumv-m|40.750|+5.61%|676|144|64|49|
|leanpackviewnormglumvfixed-v|40.872|+5.92%|629|144|64|49|

各组重放与 base-d 相比，首选 token 均为 474/477 一致。最后一项保留切片视图并特化单 token 图。64 个融合 SwiGLU 每个替代原来的 gate/up GEMV 和激活。仅把自写 GEMV 换成带激活的版本，在上述第二行比第一行再快约 0.25%。比较时要注意计数口径，Inductor 生成的激活 kernel 可能也带有 striped_mv 字样，统计脚本对自写 _mv 使用完整名称匹配。

```bash
cd ../round2
python3 verify.py base-j leanpacknormmv-m leanpacknormglumv-m leanpackviewnormglumvfixed-v
```

## 把矩阵向量乘法扩展到全部投影

2 号卡对照，顺序为下表 2–5 行，然后运行第 1 行。每个模式独立重启，8 个提示各生成 256 token。每组 8 次都快于同卡原版，短题 13/16，8 条自由回答均与原版有差异。

|模式|tok/s|相对 base-w|每步 kernel|固定历史下的首选一致数|
|---|---:|---:|---:|---:|
|base-w|38.367|对照|900|477/477|
|leanpackviewnormglumvfixed-w|40.482|+5.51%|629|474/477|
|leanpackviewnormglumvwidefixed-w|40.601|+5.82%|629|473/477|
|leanpackviewnormglumvwideheadfixed-w|40.662|+5.98%|629|473/477|
|leanpackviewnormglumvwidehead-w|40.652|+5.95%|628|473/477|

wide 用自写 GEMV 计算拼接后的 48 个 GDN 投影。head 加入整个 248320 行的输出词表投影。最后两组在 trace 中每步有 193 个 _mv 和 64 个 _swiglu，没有剩余厂商 GEMV。head 单独的速度变化为 +0.15%，6/8 次更快。最后两组仅差单 token 编译特化，速度差距很小。输入合并和全词表投影都保留了原始权重和完整输出维度。

```bash
cd ../round2
python3 verify.py base-w leanpackviewnormglumvfixed-w leanpackviewnormglumvwidefixed-w leanpackviewnormglumvwideheadfixed-w leanpackviewnormglumvwidehead-w
```

## 更大分块和读取顺序

在第三轮目录中设置 MODEL 和 CUDA_VISIBLE_DEVICES，以下脚本可分别单独运行。结果文件在 [results](results) 中，按脚本名对应，retest_tiles 对应 retest，pla_scan 对应 pla。微测用来筛选参数，最终以无 profiler 的服务端到端结果为准。

- [tiles.py](tiles.py) 扫描 1024–8192 列，对非整除的尾块加掩码。共 309 条记录。[retest_tiles.py](retest_tiles.py) 按投影类型抽取真实权重，采用独立随机输入。每项候选前后插入上一个版本，顺序正反交替，取 3 轮。以相邻两次对照的平均耗时除以候选耗时再减一。
- 真实权重单算子测试中，下投影的 8192 列、32 warp、256 组交错读取快 2.43%，输出投影 2048 列、16 warp 顺序读取快 2.16%。在完整服务中同时启用这两项的 tile 版本在 3 号卡仅 40.615 tok/s，比该卡的较小分块组合还慢。不同 kernel 交替执行时测得耗时与单独重复同类算子不同。4 号卡结果为 40.140 tok/s。保留这些记录用于反例。
- [stride.py](stride.py) 试验与行数互质的步长及多种交错读取顺序，每类前四名各复测 4 次。down 表示只把下投影换为大分块，order 表示同时将下投影访问行改为 (133 × 程序序号) mod 5120，并调整其他矩阵的交错顺序。读取顺序本身无须改变权重。
- [layout.py](layout.py) 将 gate 和 up 权重按不同大小交错存储，6 种物理布局在复测中均无稳定收益，服务没有采用该布局。
- [pla_scan.py](pla_scan.py) 探测当前 PLA 包实际编译的参数。只有 7 组可调用，使用相互独立的 48 个状态槽，另测空槽，记录 BF16 输出及 FP32 状态与默认路径的差别。该私有接口受安装包版本限制。

## 3 号卡复测与单独替换下投影

|模式|tok/s 中位数|相对 base-t|与原版首选 token 一致|
|---|---:|---:|---:|
|base-t|38.591|对照|477/477|
|leanpackviewnormglumvwidehead-d|41.018|+6.29%|473/477|
|leanpackviewnormglumvwideheadtiledown-d|40.811|+5.75%|471/477|
|leanpackviewnormglumvwideheadtileorderdown-d|40.956|+6.13%|471/477|
|leanpackviewnormcarryglumvwidehead-d|40.982|+6.20%|474/477|
|leanpackviewpairedregateglumvwidehead-d|40.773|+5.65%|473/477|

第二行的 8 对请求提升 6.07%–6.72%。第三行和第二行相比，将下投影改成大分块，同时使用 103 组交错读取 GDN 输入，8 次都变慢，降幅中位约 0.51%。第四行调整行访问顺序后仍略慢。carry 保持 MLP 之前的中间残差为 FP32，速度变化约 −0.09%，与原版固定历史的平均 KL 从 0.000477 降至 0.000344 nat，长回答有 2/8 相同。配套独立短题及不带采集逻辑的服务测量见 [第二轮](../round2/README.md)。

```bash
cd ../round2
python3 verify.py base-t leanpackviewnormglumvwidehead-d leanpackviewnormglumvwideheadtiledown-d leanpackviewnormglumvwideheadtileorderdown-d leanpackviewnormcarryglumvwidehead-d
python3 heldout.py base-q leanpackviewnormglumvwidehead-d leanpackviewnormcarryglumvwidehead-d
```


## 按实际投影顺序交替访问

[mixed.py](mixed.py) 用真实权重和合成激活交替执行不同形状的投影，投影之间没有完整注意力或归一化。这项微测筛选出不改变所测输出的行排列，10 次复测相对原有自写 GEMV 的中位增益为 0.27%。[原始记录](results/mixed.jsonl) 含各形状候选和联合测量。提交的 mix 组合还使用了 stride 扫描选出的词表行顺序。

3 号卡 leanpackviewnormglumvwideheadmix-y 达到 41.1047 tok/s，同卡邻近原版 base-z 为 38.5932 tok/s，提升 6.51%。与速度版 leanpackviewnormglumvwidehead-d 的 41.0176 tok/s 相比，额外增幅 0.21%，6/8 次更快。两者的 8 段输出、16 道短题和 3 个固定前缀的重放 logits 哈希均相同。相对原版仍有 4/477 个首选 token 不同，全部 8 条长回答有差异。仅做了单轮端到端验证，未设为 fast 的默认值。
