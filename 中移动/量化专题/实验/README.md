# 第十六章实验复核说明

复核包对应总体技术方案中的 INT8/INT4 量化适配与推理优化。本文中的页码均为该章独立页码。版本号是实验目录名，和正文表述的顺序相互独立。

## 一  只核对结果

在解压目录下进入 `实验`，使用 Python 3.11 或 3.12。此步不需要显卡、推理环境和网络。

```bash
cd 实验
python scripts/recompute.py
```

脚本先按包根目录的 `SHA256SUMS` 核对文件，再把计算脚本和原始数值记录放入临时目录，重新计算各项统计并和 `derived` 逐表比对。使用 `--output /path/to/new_tables` 可把结果保存到一个新目录。直接执行 `python scripts/evidence.py` 会在当前实验副本重建 `derived`。

| 希望核实的内容 | 建议文件 | 对应章节页 |
|---|---|---|
| 同一配置是否同时满足两个指标 | derived/qualification.csv | 6、70 |
| 每个任务的得分、失分与纠正题数 | derived/score.csv 及各运行目录的 ceval.jsonl、gsm.jsonl | 67—70 |
| 单请求和并发下的答题差异 | derived/single.csv、single_flip.csv、shards.csv | 69 |
| 整批输出、请求指标和逐轮时延 | derived/throughput.csv、rounds.csv 及各运行目录的 speed.jsonl | 63—66 |
| 引擎版本、页跨度、缓存量和两次启动失败 | results/environment.json、derived/inventory.csv、各运行的 startup.json | 4、56、60 |
| 四位码字及两种页跨度 | scripts/trace_record.py、results/trace262.json、replica/trace262.json | 43、49 |
| 具体层、分组、位宽及缩放指数 | 各运行的 conversion.json、results/smooth.jsonl、aware.jsonl、refit4.jsonl、derived/groups.csv | 18—25、32、64 |
| 内核开销、设备事件与缓存分配 | derived/profiles.csv、cache.csv 及 pr、probe 系列目录 | 33、56、60 |
| 从模型重新生成算子证据 | replica、derived/operators.csv、timings.csv，主测与复测按文件和行号配对 | 63 |
| 整数矩阵库与原内核的固定输出核对 | derived/kernel_match.csv，n11 对 xltune、n10 对 xlt3，分别检查三档各五轮 | 65 |
| 长表检索与输入匹配 | derived/retrieval.csv 及对应运行的 retrieval.jsonl | 48、60、65 |

CSV 使用 UTF-8 编码。gain、loss、accuracy、point_delta 等字段均为比例，例如 0.2 对应 20%。sec 为秒，ttft、tpot、e2e、p95 为毫秒，内核微测的 us 为微秒。空白表示无此项测量，事件计时保存在请求或内核记录中。

### 从码字核对到物理地址

在本目录执行 `python scripts/trace_record.py` 可独立复算正文第 43、49 页的四位编码和地址。使用公开构造的向量，保存随机种子与符号、两种页面跨度、四个头的写入字节和槽外保护区长度。CPU 参考实现从目标向量逆变换得到键，模拟 BF16 舍入，重新完成归一化、蝶形旋转、二分查找、数值编码和半字节组装。两张设备分别完成同一套写入，紧排及页尾填充 512 B 时的记录均通过核对。此例只验证格式与地址，模型张量回放与在线质量另行计量。

在配套设备上可使用以下命令核对一张新卡。输出路径须尚未占用。

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/trace_record.py --device --output /path/to/new_record.json
```

## 二  先固定比较对象

### 判断方式

本章按同一任务两版的答对数之差除以基线答对数计算相对损失，保留负值。正确率绝对变化另列。两套题的相对损失均须严格低于 1%。固定工作量服务测试按同一物理卡、同一输入词元数、同一输出词元数、同一并发数和同一预填充调度上限的吞吐中位数相除，增幅须至少为 20%。按未舍入值判断。只做单项测试的版本在表中标为独立对照。

基线使用同机部署的厂商适配引擎和未量化 BF16 权重，常规服务显式选择 FLASH_ATTN。规范书第 4.4.5 节备注规定按第一阶段摸排时芯片厂商官方引擎数据确定项目基线。本章单机实验是技术证据，完整项目验收另以规定环境和双方确认记录为准。

### 主要运行编号

各版本和基线的逐一配对见 `scripts/evidence.py` 中的 `pairs`。每组配置依次列出计时、中文、数学三对运行编号。不同卡上的时延没有相除。早期的数学评测按同一份独立基线 base 评分。记录中明确列出实际卡号。

| 技术选择 | 量化版与参照 | 使用范围 |
|---|---|---|
| 直接八位、直接四位 G64、混合权重 | q810、q410、mix10 对 ref10 | 六项固定工作量及中文。数学为 a8、w4、mix 对 base |
| 直接四位 G32、输入感知 G64 | g32 对 ref15、aware 对 ref11 | 两组分别扣除同卡基线。数学以 base 为参照 |
| 四位 G32 三次尺度重估 | fit4 对 ref10b，复测 fit2 对 ref2 | fit4 的数学参照为 base。fit2 使用随包统计表，在同一张卡上配齐两项评分和速度 |
| 只改变键值编码的次序对照 | fit2 与 w4kv2，repeat_w4kv2 与 repeat_fit2 | 第二组先测四位缓存，再测浮点缓存。每组均在一张卡上执行，按同一方向比较，见 derived/kv_fixed.csv |
| 四位权重与四位缓存 | w4kv2 对 ref2 和 fit2 | 固定 G32 重估权重，启用四位键值及专用读写，加入长表检索 |
| 仅四位缓存、八位权重与四位缓存 | rot10、joint10 对 ref10 | 数学为 rot、joint 对 base |
| 自适应八位 | adapt、adapt2、rep8 | 首版、单行缩放改写及独立同卡复测。rep8 全部参照 ref8 |
| 联合配置 | adkv13 对 ref13、f7 对 r7、both9 对 ref9 | 依次为通用读写、专用读、专用读写。三对均有同卡性能和两套题的完整记录 |
| 整体重新部署 | packed、repeat_both9 | 统计表重启、固定工作量抽查及短表检索。repeat_both9 还使用从公开数据重新生成的中文验证集 |
| 分层保护 | skip、route、padded | 无有效后端、页视图不兼容、修复后的混合后端。启动失败记录只用于诊断 |
| 结构迁移 | d8、d4 对 db | 全注意力结构的 56 个前馈投影。未启用主体模型专用缓存内核 |
| 长输入逐项优化 | xl2 对 xl0、xlboth 对 xlbase、xltune 对 xlref4、xlt3 对 xlb3 | 默认联合版、专用读写、大矩阵分块、整段调度。xlp 与 xlr 另作分层保护对照 |
| 长输入分组激活 | gxl15 对 gref15、gxl9 对 gref9 | 调度上限分别为 4,608 和 32,768 |
| 长输入设备整数库 | n11 对 nref11、n7 对 nref7、n10 对 nref10 | 第一对分段，后两对整段。n7 为整段全项测试，n10 为独立性能复核 |
| 单请求质量复核 | solo_orig、solo_dual、solo_four 加组号 | 八个单卡实例按输入顺序分组。每组在同一设备上跑三种配置。逐题匹配输入摘要和参考答案 |

### 原始数据怎样变成结论

1. 固定负载采用词元编号序列，起点取 1000 加批内序号乘 3000，再加正式轮次乘 79。每个工况预热一轮，再实测五轮。每轮由一台本机客户端发起整批请求，至全部流结束停表。请求事件数组的元素为相对请求发起时刻的毫秒数。批次墙钟时间与每路完成时间分别保留。
2. 代码重新计算每个压力输入的摘要、每路输出词元数、首词时间、后续间隔及总吞吐。每档使用五轮吞吐的中位数。时延按所有正式请求汇总，P95 在相邻顺序统计量之间线性插值。工作簿保留逐轮值。
3. 题集测试使用自然停止。中文每题最多 8 个输出词元，去除首尾空白后只接受一个 A 至 D 的大写字母。数学上限为 768，只解析最后一行四个井号之后的规范数值。未提取、达到上限两列可重合。得分逐题比较，按总题数做微平均。
4. 若一道题在两版之间由错变对，记作纠正。反向为失分。复核器逐条重算正误，检查量化答对数等于基线答对数加纠正数再减失分数。基线答对 D 题时，1% 以下最多允许净失去 floor((D−1)/100) 题。工作簿中的余量再减去实际净失分。
5. 固定负载、合成长表检索、中文与数学没有相互代用。长输入性能与自然题长下的精度对应同一配置。36 份长表检查跨页读取，不能推断所有长文档推理均无损。
6. 归档仅收录完整运行和明确用于故障分析的记录。开发时的少量抽样问答和一次误用并发客户端的分组试跑均已排除。单请求试验逐组检查客户端线程数、服务端采样并发数、输入摘要、题号与完整性。

## 三  在同类设备上重新运行服务

### 环境和输入

采用与 `results/environment.json` 一致的 PPU 运行环境。设备为单卡 ZW810E 96 GiB。使用配套驱动、PyTorch、Triton、vLLM 及 SAIL，未在系统安装目录修改推理引擎。安装包号和引擎启动标识均已保留。设备运行依赖厂商版本，普通 CPU 环境可执行第一节的数值复核。

主体模型使用工作区已有的 BF16 检查点，迁移对照使用 ModelScope 的 [全注意力结构检查点](https://www.modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct)。文件清单分别为 `checkpoint_hybrid.json` 和 `checkpoint_dense.json`。模型名见正文第 4 页。为控制分发体积，归档保留文件长度和 SHA-256，不打包原始模型权重。使用目录中的同名文件核对版本，后续仓库的同名分支内容可能发生变化。

- [C-Eval](https://github.com/hkust-nlp/ceval) 取公开验证集。数据仓库为 [ceval/ceval-exam](https://huggingface.co/datasets/ceval/ceval-exam/tree/617524a00b307ff6f9933702f724131fe12ca7ce)。52 个分片和校验值见 `ce_sources.json`。按学科文件名排序合并 1,346 题。
- [GSM8K](https://github.com/openai/grade-school-math) 取主版本 [test.jsonl](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl) 共 1,319 题。SHA-256 为 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`。
- 上述两套题均未参与校准。原始问题和完整回答不随包分发，保留输入标识、参考答案、抽取结果、正误、回答摘要以及必要的长度与停止标记。合成工单和校准输入由脚本按种子生成，没有客户业务数据。
- 已验证的公开数据转换依赖为 PyArrow 18.1.0 和 NumPy 1.26.4。如果传入已核验的 `CEVAL_JSON` 和 `GSM` 路径，可离线评分。使用 `--download` 时只取所选评测需要的公开数据集。该参数不下载模型。

### 一条命令启动、评测并关闭局部实例

以下命令均在 `实验` 内执行。MODEL 为本地检查点的绝对路径。卡号与端口是示例，输出目录必须尚未创建。在同一张空闲卡上按顺序执行各命令。脚本保留原有运行记录，在新目录校验模型、复制模块及统计表，启动仅绑定 127.0.0.1 的实例。客户端退出后关闭本次实例。

```bash
export MODEL=/path/to/hybrid_checkpoint
export PPU=2
export EXP=/path/to/new_reproduction

python scripts/reproduce.py --preset both9 --card "$PPU" --port 28601 \
  --output "$EXP/check" --tests quick retrieval

python scripts/reproduce.py --preset ref9 --card "$PPU" --port 28602 \
  --output "$EXP/base" --tests speed ceval gsm --download

python scripts/reproduce.py --preset both9 --card "$PPU" --port 28603 \
  --output "$EXP/joint" --tests speed ceval gsm --download

python scripts/reproduce.py --preset fit2 --card "$PPU" --port 28604 \
  --output "$EXP/four" --tests speed ceval gsm --download

python scripts/reproduce.py --preset w4kv2 --card "$PPU" --port 28607 \
  --output "$EXP/four_kv" --tests speed ceval gsm retrieval --download
```

短检查 quick 只测单路两档。speed 为六档常规负载。extended 采用三档长输入和长表检索，longspeed 仅测长输入吞吐。扩展实例的整段全项运行示例如下。

```bash
python scripts/reproduce.py --preset nref7 --card "$PPU" --port 28605 \
  --output "$EXP/long_base" --tests extended ceval gsm --download

python scripts/reproduce.py --preset n7 --card "$PPU" --port 28606 \
  --output "$EXP/long_int" --tests extended ceval gsm --download
```

新记录位于每个输出目录内的 `results/repeat_运行编号`。复测的服务参数由归档的 args.txt 恢复。CAL_TABLE=1 直接加载校准统计，替代运行时读取原始中间量。整模型仍从 BF16 检查点加载后逐投影转换，显存峰值应按转换前的模型和工作空间核算。多个请求的调度顺序会变化，不能要求两次问答的题号得失完全一样。吞吐比较使用同卡、同负载的配对中位数。

复测四位权重下的缓存差异时，使用同一张空闲卡依次调用 `--preset w4kv2` 和 `--preset fit2`，两次均指定 `--tests speed ceval retrieval`。这次复测比较固定权重后加入四位缓存和专用读写的差异，只评价性能、中文与长表检索，保留独立对照标记。

### 比较两个运行目录

同卡先后运行两次后，直接传入上述两个输出目录。也可传入归档结果下的两个实例目录。下面第二条命令使用归档记录，第三条命令比较相同四位权重下是否压缩键值的差异。

```bash
python scripts/pair.py "$EXP/base" "$EXP/joint" --json "$EXP/joint_report.json"
python scripts/pair.py results/ref9 results/both9
python scripts/pair.py results/fit2 results/w4kv2
```

工具先检查卡号、引擎版本、模型配置摘要与调度预算。性能对照核实输入词元和各次输出工作量，质量对照核实题号和参考答案。两次运行应由使用者在同一台机器、同一物理卡上完成，卡号本身不能区分两台机器。只有使用高精度基线、完整的两套题及正式计时，工具才按专题的两个阈值判定。其余情况显示独立对照。报告路径使用未占用的文件名。

## 四  保持服务常驻及切回基线

在 `实验` 中直接运行以下命令，可以在前台保留实例。参数为单卡示例。每次使用新的 RUN 名称。启动时会核对检查点配置、量化布局及统计表摘要。使用 `python scripts/model_id.py hybrid` 可在启动前逐文件核对整个检查点。全部指令都只在本机回环接口提供服务。

```bash
export MODEL=/path/to/hybrid_checkpoint
export CUDA_VISIBLE_DEVICES=2
export PORT=28607
export Z=/path/to/scratch
python scripts/model_id.py hybrid
WQ=adapt2 TQ=turboquant_4bit_nc RHT=1222 FASTKV=both CAL_TABLE=1 \
  RUN=demo01 bash scripts/serve.sh
```

服务启动完成后，在另一终端可检查健康状态并按相同的原始测量方法运行客户端。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:28607/health
PORT=28607 RUN=demo01 python scripts/client.py quick retrieval
```

前台进程接收中断并释放设备后，在同一终端运行 `RUN=demo02 bash scripts/serve.sh` 即进入 BF16 对照。上例的量化开关只对当前命令生效。切换权重、随机符号、码本、记录长度或保护名单时重新建立缓存。禁止跨格式解释旧页。原始权重文件只读，运行时扩展由专用工作进程安装。

| 开关 | 含义及限定范围 |
|---|---|
| WQ=w8、w4、g32 | 逐输出通道八位，或 64、32 项分组四位。激活保持 BF16 |
| WQ=mix | 4 至 59 层的门控和上投影使用四位，其余目标投影使用八位 |
| WQ=aware、fit4 | 四位输入感知缩放，或增加三轮组内尺度重估。两者分别使用 64、32 项分组 |
| WQ=adapt2 | 256 个物理投影采用八位权重，按校准选择其中 201 个模块的多行整数计算 |
| CAL_TABLE=1 | 从 calibration.safetensors 读取 768 个统计向量。没有原始激活时，对使用校准的版本启用此项 |
| TQ=turboquant_4bit_nc、RHT=1222 | 键使用 16 级质心及范数修正，值用四位均匀编码，查询与键共享符号向量 |
| FASTKV=both | 256 维、24 个查询头、4 个键值头、每头 262 B 的专用写入与读取。独立读取版本的参数按 f7/args.txt 复核 |
| PROTECT=padded | 对 47、51、55、59 层保留 BF16，按真实页跨度建立缓存，仅在独立保护试验使用 |
| EXTENDED=1 | 请求上限 32,832 词元，默认预填充调度上限 4,608。整段试验另设 PREFILL=32768 |
| LONGTILE=1 | 多行常规整数路径在 1,024 行起采用大矩阵分块 |
| GROUP_ACT=1 | 探索性分支。在原来 55 个浮点输入模块中，44 个按输入列分组。只在 1,024 行及以上启用分组整数乘法 |
| NATIVE_MM=1 | 对通过常规校准且符合大矩阵条件的输入使用设备整数库，再按原顺序乘行、列尺度。与 GROUP_ACT 是两个分别测量的方案 |
| SOLO=i/8 | 按原始顺序取余数为 i 的题。客户端只用一个工作线程。官方题目序号与排序位置分别保存 |

页内服务选项经过特定形状验证。特别是四位专用读写只覆盖对应的头维、布局、分组查询和范数修正。通道配对的四位权重存储和键值半字节存储具有不同寻址方式。K8/V4 和 K4/V8 的动态分配是张量回放对照。容量表中的理论有效载荷、引擎估算和实际并发量应分别使用。

## 五  从原始模型重建数值试验

此步骤会生成中间激活与代表性量化权重文件，仅写入新指定的工作目录。实际运行使用约 8.6 GiB 临时激活，另有导出文件、编译缓存和测量结果。预留充足空间。在同一设备上按顺序执行，避免让其他服务参与微测。

```bash
MODEL=/path/to/hybrid_checkpoint CUDA_VISIBLE_DEVICES=2 PORT=28608 \
  bash scripts/rebuild.sh /path/to/fresh_operator_run
```

脚本先核对模型，再以独立 eager 实例采集 8 条确定性输入。0—3 号用于校准，4—7 号用于检验。之后顺序执行权重试验、校准、量化文件往返、键值回放、各类读写内核验证与矩阵分块试验。生成的 `results` 用于核对模块数量、误差趋势和计时分布。不会替换本包中的发布记录。

| 实验组 | 入口 | 记录 |
|---|---|---|
| 采集 | capture.py、calib.py、worker.py | capture、cal 下的 manifest.jsonl |
| 逻辑矩阵与首位变化 | weight_scan.py、margins.py | weight.jsonl、margin.jsonl |
| 导出与拒绝错误 | artifact.py | reload.json |
| 八位校准与四位重估 | smooth.py、aware4.py、refit4.py、cal_table.py | smooth、aware、refit4、calibration |
| 权重乘法 | micro.py、lowbit.py、boundary.py、intmm.py、nibble.py | micro、sweep、boundary、intmm、nibble |
| 大矩阵及分组 | large.py、groupfit.py、groupmm.py、groupcheck.py、biggest.py、vendor.py | 同名 jsonl |
| 键值分配与旋转 | kv_eval.py、kv_policy.py、bins.py、rotate.py、edgeskv.py | kv、codebook、kv_policy、bins、rotcheck、rotcost、value_edges |
| 分页与隔离 | paged.py、padding.py | paged、padding |
| 专用读写验证 | browsekv.py、verifykv.py、mixgrid.py、writecheck.py | fastgrid、fastverify、mixgrid、writecheck |

设备事件跟踪和引擎页配置由 `profile.sh` 和 `probe.sh` 分别触发。二者的运行编号是固定的，在一份新的实验副本中执行。先复制 scripts，再在新副本中建立 results 并放入 smooth.jsonl、aware.jsonl、calibration.safetensors、calibration.sha256。跟踪时额外设置 CAL_TABLE=1。各运行目录中的 kernels.json.gz 已提取设备事件，保留内核名、时间戳和持续时长。完整 API 服务日志可能含绝对路径，入包时仅保留启动参数、引擎容量、后端及必要错误行。

### 独立重建结果

主测以外，在另一份工作目录中重新加载模型，执行完整的采集、校准、权重转换、回放和内核微测。主测记录保存在 `results`，第二次运行保存在 `replica`。可在不使用设备的环境下执行下列命令。

```bash
python scripts/replay.py
```

逐行检查 26 组算子试验、14,353 行数据，除计时和计时样本外的字段全部相同。每项取各自重复测量的中位数，计算复测值与主测值之比偏离 1 的绝对值。跳过零行输入，合计 2,245 个有效项。总体中位数为 0.22%，第 95 百分位为 6.06%。细分结果见 `operators.csv` 和 `timings.csv`。该分布反映各类算子的复测差异，端到端吞吐另做同卡对照。

SafeTensors 的元数据键顺序会影响文件摘要。校准文件的 768 个张量和元数据经逐项核对相同。复测仅归档其独有的头部与摘要，复核器使用主测的相同张量区段恢复复测字节并核对文件。12 份代表性权重的往返试验分别检查内容、异常检测与误差，保留各自文件摘要。跨次比较跳过这 12 个摘要。

将 `python scripts/replay.py` 后面加上新生成的 `/path/to/fresh_operator_run/results` 路径，可比对另一次运行。在同一配置上，计时受设备负载和编译版本影响。数值复核以固定的软硬件版本和模型清单为条件。

## 六  证据范围和读数差异

- 同一条输入在多请求环境中可能进入大小不同的矩阵。浮点求和次序、输入量化和单行路径会造成少量答题差异。比较时保留各版原始分数，未把不同版本最好的精度和速度拼接起来。
- 实验记录包含正向结果与失败对照。某组核函数通过输出验证，只说明它与指定参考之间的差异受控。量化本身对任务得分的影响由完整评测回答。
- 编解码误差、相对任务损失和准确率差分母不同。报告中的局部相对二范数不适用 1% 任务损失阈值。后端容量不能当作实际并发上限。
- 本章只验证所列单卡、引擎、模型结构和输入条件。未对所有模型、跨卡切分、在线业务分布或跨平台兼容性作无条件外推。
