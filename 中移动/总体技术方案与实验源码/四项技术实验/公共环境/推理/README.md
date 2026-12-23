# 推理实验复测手册

从本文件所在目录运行 `python -B tools/audit.py --json` 可离线核算主要指标。复测示例沿用采集时的设备编号。运行服务之前应先分配独占空闲卡组并调整脚本里的设备和端口。不要将在线命令写入离线复核流程。

## 3　准备独立的实机工作目录

实测节点使用真武 810E，每张卡 96 GiB。`raw/inventory/platform.json` 记录 Linux、CPU、Python、推理框架、算子库版本及关键实现文件的摘要。`topology.json` 记录设备间的连接关系。主对照的安装包为 vLLM 0.33.0+v0.1.0.ppu2.2.1、PyTorch 2.13.0+v0.1.0.ppu2.2.0。启动日志中的引擎开发版本另行记录。机器需要与这些软件配套的厂商驱动和运行库。每次使用一组已分配给测试的空闲设备，保持同一对照内物理卡号和顺序不变。

```bash
python tools/prepare.py /tmp/ppu-run
cd /tmp/ppu-run
export HYBRID=/models/hybrid
source env/lab.sh
python tools/inventory.py
python tools/inventory.py HYBRID
python tools/paired.py short smoke 0 --port 29491 --dry-run
python tools/paired.py short smoke 0 --port 29491
```

`tools/prepare.py` 创建空的记录、模型和数据目录，并把归档位置写入 `.measurement-root`。`env/lab.sh` 设置运行路径和本地服务环境。推理进程只监听 127.0.0.1，服务名为 `lab`。`--dry-run` 只打印命令。正式运行前检查端口是否空闲。双服务对照按顺序使用给定端口及其后一个端口，三组对照再使用下一个。每次用新的编号，防止把不同进程产生的数据接在一起。

### 3.1　模型与试验文件

| 代号或相对目录 | 本次采用的检查点或数据 | 用途 |
|---|---|---|
| `HYBRID` | Qwen3.8-27B，BF16，保留配套视觉与预测参数 | 单卡、多卡与多模态主对照 |
| `DENSE` | Qwen2.5-7B-Instruct | 独立草稿和自训预测器的目标模型 |
| `DRAFT` | Qwen2.5-0.5B-Instruct | 连续起草 |
| `SMALL`、`MIDDLE` | Qwen3.5-2B、Qwen3.5-9B | 结构与兼容性检查 |
| `models/gl9`、`models/ds16`、`models/k16` | GLM-4-9B-0414、DeepSeek-V2-Lite-Chat、Kimi-VL-A3B-Instruct | 跨结构接入与逐题判分 |
| `models/ds27` | RedHatAI/Qwen3.8-27B-speculator.dspark | 主模型配套的并行预测器 |
| `models/main235` | Qwen3-235B-A22B | 全部分片核验和多种并行部署 |
| `models/block_markov.pt` | 四位置试验预测头 | 验证块内依赖 |
| `QLAB` | 随包提供的量化脚本和校准统计 | 低比特执行、四位 KV Cache 和分页对照 |

`raw/inventory/files.json` 保存实际参与加载的文件名、大小和 SHA256。主检查点沿用试验节点上的版本。只持有同系列其他权重时，新结果应单列，避免与原始测量混算。主试验入口会校验配置、词表和权重索引。`tools/inventory.py HYBRID` 则会逐个读取权重文件检查内容。按各数据源及模型的使用条款取得本地副本。下载示例只需执行所选实验涉及的命令。

```bash
python src/getmodel.py Qwen/Qwen2.5-7B-Instruct models/dense
python src/getmodel.py Qwen/Qwen3.5-9B models/middle
python src/getmodel.py Qwen/Qwen2.5-0.5B-Instruct models/draft
python src/getmodel.py ZhipuAI/GLM-4-9B-0414 models/gl9
python src/getmodel.py deepseek-ai/DeepSeek-V2-Lite-Chat models/ds16
python src/getmodel.py moonshotai/Kimi-VL-A3B-Instruct models/k16
python src/gethf.py RedHatAI/Qwen3.8-27B-speculator.dspark models/ds27
python tools/inventory.py DENSE DRAFT MIDDLE gl9 ds16 k16 ds27
```

`getmodel.py` 通过 ModelScope 分段读取并按公开清单核对。`gethf.py` 按对应仓库的文件清单与提交号核对。下载端默认分支更新后，需要再与试验清单比较。脚本把检查点放在本次工作目录内。使用已有检查点可把 `DENSE`、`DRAFT` 等设置为绝对路径。

`env/lab.sh` 根据归档位置定位量化工具。自训预测头保存在 `$ARCHIVE/models`。如需使用它，复制 `$ARCHIVE/models/block_markov.pt` 到工作目录的 `models` 后运行 `python tools/inventory.py markov`。基础模型权重、原始桌面附件、运行库和完整题库均由使用者所在的运行环境提供或按公开来源下载。

### 3.2　题集和长文本资料

```bash
python -m pip install --target "$T/cache/reader" -r requirements-data.txt
PYTHONPATH="$T/cache/reader:$PYTHONPATH" python tools/datasets.py
python src/longfiles.py
cmp raw/inventory/longbench.json "$ARCHIVE/raw/inventory/longbench.json"
```

`tools/datasets.py` 按已记录的版本取得 C-Eval 的 52 份验证集文件，以学科名排序后构造 1346 条记录。GSM8K 使用 1319 条测试记录。两者均与原始文件摘要比较。已备好相同文件时也可以把 `CE`、`GSM` 分别指向验证集 JSON 数组和测试集 JSONL。`src/longfiles.py` 读取 LongBench 指定修订，长文本检索对照分别使用中文和英文的 200 个段落定位问题。

## 4　单卡对照和早期联合试验

以下命令可在隔离工作区复测单卡并检查不同卡数的可运行性。多卡性能数据使用多卡独立对照。

```bash
python tools/paired.py regular one 0 --port 29491 --quality
python tools/paired.py regular two 0,1 --port 29501 --quality
python tools/paired.py regular four 0,1,2,3 --port 29511 --quality
python tools/paired.py regular eight 0,1,2,3,4,5,6,7 --port 29521 --quality
python tools/paired.py buffer buffered 0,1 --port 29531 --reverse
python tools/paired.py edge length 0,1 --port 29541
```

`regular` 固定 BF16、最大长度 8192、最大 16 条序列和单次调度 4096 个 token，六种负载各预热一批、正式计时五批。原版保留图、前缀复用与框架自带调度，优化组启用 `cworker.Fused` 及原生两步预测。`--steps 3` 切换三步。`buffer` 用最多 8192 字节接收数据，并保留相同的流式事件计时。`--reverse` 调换服务启动次序。`edge` 在同组卡上运行原版、两步、三步，按重复输入分别控制回答长度。

轮换启动试验增加三批独立输入组，每组每种负载正式测八批。第一列输入指定卡数，第二列是按进程次序列出的物理卡号。下面以双卡为例。使用 1、4 或 8 卡时替换两个参数以及对照编号中的卡数。

```bash
bash env/hold.sh 2 0,1 29601
python src/series.py "+hb2q 0,1 --port 29602 | qual:both stop"
```

服务测得的原始记录位于 `raw/编号`。`runner.json` 记录设备、参数、启动时间和检查点摘要。正式请求按输入 ID 序列的摘要一一配对，预热批次的 `rep` 为 −1。`regular.jsonl`、`rep_b.jsonl`、`rep_c.jsonl` 与 `hold.jsonl` 保存整批时间、每条响应流和计数器差值。`ceval.jsonl` 与 `gsm.jsonl` 独立保存允许正常结束的题集记录。性能的分母是从整批提交到最后一个流关闭的时间。

`tools/paired.py` 自动关闭自己启动的服务。`src/series.py` 适合执行多项测量指令，`+` 开头表示新建服务。对需要手动检查的服务，结束时执行 `python src/series.py "编号 stop"`。它只操作该工作目录中对应实例的停止标记。启动失败时检查 `logs` 中的运行记录和实例自己的 `service.log`。复测使用新编号，图缓存目录也随之独立。

### 4.1　更换主干与完整数学题面

```bash
python tools/inventory.py HYBRID MIDDLE
bash env/checktext.sh 1
bash env/checktext.sh 2
```

这组试验的单卡使用 12 号设备，双卡使用 14、15 号设备。四个端口分别从 26631 和 26635 起用。每种卡数上用两套权重分别启动原版、投影合并与两步预测服务，保持同一模型两次启动所在的卡组一致。两组物理卡的服务启动顺序相反。测试时保留不变的权重精度、每批调度预算和 8192 个 token 的长度上限。

`src/transfertext.py` 生成全新巡检记录，六种输入、输出与并发组合各预热一次，再计五批。另一组按题号的摘要顺序取 GSM8K 题目，前 9 题预热，后 90 题用于计时。单路和八路交替，各计十批。原题按完整答题的提示提交，固定返回 64 个 token。因为部分输出已经出现结束标记，核查时应检查每题是否出现结束标记。计时输出不参与准确率。主模型的题面摘要与原版完整题集记录核对，较小模型在四次启动中另做两套完整题集。详细记录在 `raw/x{1,2}{l,s}{r,v}`，其中名称中的 l、s 表示主模型、较小模型，r、v 表示原版、投影合并与两步预测。

## 5　单卡计算与候选验证

### 5.1　装载、算子和静态图

```bash
python src/checkpoint.py HYBRID DENSE
python src/guard.py
CUDA_VISIBLE_DEVICES=0 python src/readrun.py HYBRID 5
CUDA_VISIBLE_DEVICES=0 python src/workbench.py norm proj low
python src/series.py "+cold 0 --cache graph_run --port 29621 | time:regular stop"
python src/series.py "+eager 0 --enforce-eager --port 29622 | time:regular stop"
python src/series.py "+warm 0 --cache graph_run --port 29623 | time:regular stop"
```

`readrun.py` 读取实际参数并写入设备端目标区域，模型载入与微基准分开运行。两次图服务复用同一个试验缓存目录，普通执行用独立目录。主服务默认也开启图执行，原版的吞吐比较保留这个条件。`workbench.py` 的各组测量记录在 `raw/inventory/micro_*.jsonl`。主模型的合并投影逻辑见 `src/cworker.py`，每个 Worker 单独保存层号、对齐宽度和共享存储检查结果。

### 5.2　三条投机解码路径

```bash
python src/draft_pad.py
python src/series.py "+target 0 --mdl DENSE --port 29631 | time:regular time:style domain stop"
python src/series.py "+draft3 0 --mdl DENSE --spec 3 --draft models/draft_aligned --port 29632 | time:regular time:style domain stop"
python src/series.py "+mtp2 0 --spec 2 --port 29633 | time:regular time:style time:group stop"
python src/series.py "+parallel7 0 --dspark models/ds27 --spec 7 --port 29634 | time:regular time:style time:group stop"
```

独立草稿先逐项比较 token 与 ID，仅补齐没有对应有效 ID 的参数行。原生预测与配套预测器的目标模型都是主模型，分别与它的原版服务比较。自训的四位置预测器使用全 Attention 对照模型。它的验证器采用同步调度，因此还保留了同一调度方式的目标模型独立执行结果。

```bash
python src/series.py "+sync 0 --mdl DENSE --no-async-scheduling --port 29641 | time:regular domain stop"
python src/series.py "+block4 0 --mdl DENSE --block --spec 4 --port 29642 | time:regular domain stop"
BLOCK_VARIANT=markov BLOCK_TAU=.2 python src/series.py "+screen4 0 --mdl DENSE --block --spec 4 --port 29643 | time:regular domain stop"
```

要从本次生成的样本重训预测头，可在未放入预测头文件的新工作目录中执行下面的步骤。训练集、验证集和测试集按请求编号隔离。重新生成教师回答时，用 `teacher` 测量指令代替复制样本的命令。每次服务的生成序列都可能受批次划分影响，应随新权重保存对应的样本摘要。

```bash
cp "$ARCHIVE/raw/train/teacher.jsonl" raw/train/
CUDA_VISIBLE_DEVICES=0 python src/latent.py
CUDA_VISIBLE_DEVICES=0 python src/fitblock.py token 14
CUDA_VISIBLE_DEVICES=0 python src/fitblock.py plain 14
CUDA_VISIBLE_DEVICES=0 python src/fitblock.py markov 14
```

### 5.3　不同结构接入和低比特联用

```bash
python src/ktok.py
python src/checkpoint.py models/gl9 models/ds16 models/k16
bash env/archfull.sh 0
bash env/tailstudy.sh 0
python src/series.py "+joint8 0 --w8 --kv4 --spec 2 --causal-map --port 29651 | time:regular qual:both stop"
```

文本侧分词器转换需要 tiktoken 和 transformers，转换脚本核对原始规则文件摘要，使用语法树取出常量。转换后的 2922 组编码测试全部通过才写出结果。`tailstudy.sh` 使用原题原提示重新生成，只把额外提取方法作为错误归因，不改动原始计分。

`--causal-map` 对验证阶段逐行确定历史长度及可读位置，直接对应单卡多位置故障。去掉该映射的早期记录保存在 `raw/km13`。复核时同时检查数值答案提取、重复 ID 长度和服务端计数，单看吞吐会误收失效输出。

## 6　多卡加载、通信与吞吐复测

[多卡独立对照](多卡独立对照/README.md)记录同一物理卡组内的实机对照。离线核算时切回本文件所在目录。

```bash
python -B 多卡独立对照/tools/check13.py
python -B 多卡独立对照/tools/test13.py
python -B 多卡独立对照/tools/paired13.py tuned8 repeat8 confirm8
python -B 多卡独立对照/tools/end13.py tuned8
```

需要重新测量时，从该目录复制程序到一个空目录，按其中的说明执行 `bash env/run.sh`。这组程序单独读取拓扑，检查 2、4、8 卡的消息交换、计算图和服务日志，独立复测同组归约、拆组和调度。B 组和 C 组使用新输入并调换启动次序。所有吞吐按同批实际返回的 token 数核对。以下 6.1 和 6.2 使用通用实机工作目录，单独复测张量切分、装载和大规模检查点。

### 6.1　张量并行、流水分段和通信对照

```bash
python src/splitio.py example 0,1 2 1 5 0
VLLM_PP_LAYER_PARTITION=32,32 python src/series.py "+two_stages 0,1 --pp 2 --port 29701 | time:strong time:group stop"
VLLM_PP_LAYER_PARTITION=32,32 python src/series.py "+lean_stages 0,1 --pp 2 --worker-cls ppworker.Lean --port 29702 | time:strong time:group stop"
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29711 src/fabric.py audit4
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29712 src/realmlp.py audit4
```

`splitio.py` 的参数从左到右为记录名、物理卡、TP、PP、测量轮次及每段截取的层数。最后一项为 0 时读取完整分段。分片试验以各 rank 文件为准。`ppworker.Lean` 限定在不共享词嵌入的纯文本部署中。`fabric.py` 比较不同消息长度下的集合通信，`realmlp.py` 在实际 FFN 权重上验证计算、归约与批量化。通信耗时、某层加速和端到端请求速度各自保留原始分母。

调度与故障实验使用独立的副本和端口。`src/router.py` 在同一批客户端请求下检查副本选择，`src/late.py` 在已知 rank 上引入有限延迟并比对各进程事件，`src/recover.py` 核对副本退出、恢复与交付记录。故障注入只在隔离测试组中实施。`raw/fault` 记录了被影响的请求以及恢复后的唯一交付情况。`src/expertmap.py`、`src/route_read.py` 和 `src/selector.py` 对应专家分布、参数重排及选择部分层的试验，重排输出单独保存在工作目录。

### 6.2　四套大规模检查点与实际多卡运行

```bash
python src/largecheck.py
python src/bigguard.py
python src/largeplan.py
python src/getmodel.py Qwen/Qwen3-235B-A22B models/main235
python src/confirm_shards.py models/main235 raw/inventory/dense235.json raw/inventory/verify235.jsonl
python src/account235.py
```

前三个命令读取公开的索引和分片头，并对完整相邻层求分段边界。最后三个命令针对完整 235B 检查点，下载量超过 470 GB。需要预留分段下载、编译和日志空间。代码中的 `dense235` 为数据文件索引名，这套检查点实际包含稀疏专家。其他三套超大检查点只统计真实文件区间与分段容量。`account235.py` 还核对当前厂商实现中的 KV 头、路由矩阵和输入输出端归属。

以下重放脚本使用实测记录的物理卡号。八卡为 4 至 11 号，六卡为 4 至 9 号。若另选设备，需同步替换 `env/suite235.sh`、`env/pipe235.sh`、`env/slim235.sh`、`env/pressure235.sh`、`env/repeat235.sh`、`env/meter235.sh`、`env/format235.sh`、`src/format235.py`、`env/range235.sh`、`src/range235.py`、`src/meter235.py`、`src/order235.py` 和 `src/pressure235.py` 中记录的设备序列。所有命令按先后次序独占相应卡组。

```bash
bash env/suite235.sh both
bash env/pipe235.sh mixed
bash env/pipe235.sh even8
bash env/pipe235.sh dp8
bash env/pipe235.sh dp6
bash env/slim235.sh 6
bash env/slim235.sh 8
bash env/pressure235.sh
bash env/repeat235.sh
python src/readingcards.py
bash env/meter235.sh
bash env/format235.sh
python src/readtoken.py
bash env/range235.sh
python src/promptbasis.py
```

每个进程的加载占用取自对应 Worker 的日志。服务就绪等待本机健康检查，首次请求单独记录。不同启动之间文件页缓存可能发生变化，权重装载时间仅用于定位该次启动的耗时。`dp8` 和 `dp6` 在这里对应按字节求出的连续分段方案。`moepipe.Lean` 在本地 Worker 内检查模型与流水接口，并核对各段实际保留的层号及首尾矩阵。

`pressure235.sh` 单独启动两次六段流水，先运行精简装载，再运行原装载。每次都先做一轮 12 路短输入预热。正式请求为 7808 个输入 token 和 384 个输出 token，三轮分别按 12、13、16 路，13、16、12 路，16、12、13 路执行。每一批独立设置 cache salt，两个实例中的对应请求使用相同的输入。每 0.25 s 轮询一次调度状态，峰值只表示实际采到的最大值。抢占次数由服务计数器读取，完整耗时取客户端时钟。

`repeat235.sh` 读取第一轮原装载 16 路的输入摘要，重新生成并逐个核对 16 条输入。两次启动的顺序改为原装载在前、精简装载在后。预热后先按同一次序连续提交两批，再逐条单发、倒序并发，最后恢复原序。这里的次序指客户端提交任务的顺序。根据输入摘要对齐两边输出，按 token ID 比较开头连续一致的长度。这些请求不计入压力测试吞吐。

`meter235.sh` 单独核对长输入中的工单读数，先启精简装载、再启原装载。`readingcards.py` 从固定种子生成 16 张合成表，每张包含 416 个不重复的单号和互不相同的六位上行量。连续取 32 行，或每 13 行内取一个单号，按原顺序和打乱后次序各摘录一次。后两组的目标单号相同。每张表用三种提问方式各运行两轮，各轮分成三批，后轮逆转批次和提交次序。客户端保留完整文本及 token ID。输入均为 7808 个 token，允许模型在 384 个输出 token 内自行结束。

`raw/inventory/readingcards.json` 是原表和目标行，`meter6orig` 与 `meter6lean` 的 `meter.jsonl` 保存每批结果。按文本中提取到的四位单号与六位数值对依次判定，允许全角、半角冒号和周围空白。只有恰好 32 个数字对、顺序与内容全对才计作整份正确。另按单号在输出中检索，重复出现的单号无论数值是否相同都不计为正确。工作簿“摘录逐批”记录每批耗时和抢占情况，“摘录配对”按同一题核对装载前后的回答。“摘录请求”记录两种判分与严格文本核对，“逐行摘录”可按表号、轮次和单号筛选。

运行记录中的“恢复次序”把每张表同一轮的两次分散提问配在一起。第一次按用户的乱序清单查找，第二次先把清单按单号从小到大排列。两次回答都按单号回填至同一清单。取数环节不用标准答案。复核时另从原表中取出对应值。`tools/audit.py` 的 `readings.reordered` 按操作前后是否答对记录 00、01、10 和 11，分别保留逐项和整份的配对统计。

`format235.sh` 再启一个精简装载的六段服务。它对上面的六批输入各运行两次，交替调换两次执行的顺序。自由输出仅依照提示。固定格式额外限定 32 行，每行四位数字、半角冒号、六位数字，限制条件中没有带入单号或上行量。代码用一条独立的短输入做格式预热。试验数据在 `guard6lean/format.jsonl`。工作簿“格式交叉”按批保留两次用时和输出长度。批内时间包含从线程提交至客户端完成解码和初次评分的开销。

“数字核对”和“异常读数”从完整回答中重新检索目标单号，暂不要求数值长度。先检查该单号是否缺失或多次出现，只出现一次时再检查是否少于六位。剩余读数按整数比较，值相等而多出前导零的单列。对数值不符的读数，还检查原表的其他行中是否出现了这个数。这一核对只能确认数值是否相同，无法反推模型生成该数值的过程。

`readtoken.py` 只摘取 384 条实际回答用到的 token 与字串关系，先对照整个序列的解码，再逐条核实串接后的字串与留存文本相同。`tools/audit.py` 利用 `inventory/readtoken.json` 从输出 ID 重新拼出原始答案，包括前导零、空格及换行。该对应表只适合核对这些回答，不能用于还原任意请求。

`range235.sh` 使用同样的六张卡重新启动服务，先读取原来 16 张合成表，再读另外 16 张表。新表由 `src/range235.py` 用起始种子 960235 独立生成。每张表的 416 个值都从 100000 至 999999 中不放回抽样。对每张表各取连续、分散顺序和分散乱序三份清单，在两种规则下各跑一次。两次共用四位单号、半角冒号、六位读数和 32 行总数的格式，后一个规则还要求读数首位为 1 至 9。规则不含实际单号、行位置或上行量。两种规则轮换执行先后，分别用未计分短输入预热。原表和新表的结果分开汇总。

`bound6lean/newcards.json` 保存新表及目标行，`bound6lean/range.jsonl` 保存 12 批正式请求。工作簿“首位逐批”“首位配对”“首位逐行”依次列出每批用时、配对结果和保留前导零的逐行返回值。复测选择相同字段时，首位规则只适用于已知实际取值范围的字段。允许小数值补零或允许首位为零的编号应保留原有格式。

复核脚本在不加载模型的条件下使用同一张对应表还原首位试验的 192 份回答，独立生成新表并比对全部目标位置。原表中的 48 份输入摘要还逐份核对了前一次摘录试验的记录。

`src/promptbasis.py` 用本次的 tokenizer 重新编码原表与新表的 96 种完整问题，生成 `inventory/readingprompts.json.gz`。文件仅保存这些问题的 token ID、模板边界及实际出现的字节片段。`tools/audit.py` 逐条解码，按原表重拼批号、416 行明细和末尾的单号清单，再检查输入 ID 及文本是否与每次实测保存的摘要一致。

## 7　长上下文与多轮服务

```bash
python tools/paired.py context stream 0 --port 29801
python tools/paired.py pool pages 0 --port 29811
bash env/replaypool.sh 0
python tools/paired.py priority sch 0 --port 29821
python src/series.py "+multi 0 --length 131072 --budget 4096 --port 29831 | far stop"
python src/series.py "+compact 0 --length 131072 --budget 4096 --kv4 --port 29832 | far stop"
python src/series.py "+share 0 --nseq 4 --budget 2048 --scheduling-policy priority --port 29841 | shares stop"
```

`context` 对比常规 KV Cache 和四位存储的长输入处理，并单列客户端读取方式造成的时间差。`pool` 在固定 2 GiB 预算下记录块号、非连续分配、分支复用、改写、隔离与抢占。`replaypool.sh` 另取五路和六路共 33 条输入，以逐条、并发和正反顺序重放，检查输出是否一致。`priority` 比较两种引擎调度，`shares` 另外检查连续高优先级请求的放行数。`far` 检查长历史中的目标记录。检索和多轮会话的其他实现见 `src/chinese.py`、`src/sessions.py`、`src/dialogs.py` 与 `src/anchor.py`。复用实验保留原有的会话隔离键，普通吞吐对照逐次检查前缀复用计数。

## 8　在隔离桌面上重做 OSWorld 办公文件任务

### 8.1　固定任务版本和执行边界

本次节点未提供可用的 `/dev/kvm`，办公任务在独立的 Xvfb、Openbox 和 LibreOffice 会话中执行。保留官方任务说明、初始文件、待改文件名、期望文件和文件评分函数。Agent 获得桌面截图与当前可操作对象，通过受限的 UNO 文档工具执行命令。该环境不能代表完整虚拟机中的键鼠操作、跨应用任务或在线交互。

在新的隔离容器中准备 Git、Xvfb、Openbox、xauth、xdpyinfo、xdotool、setpriv、openssl、LibreOffice 及其 Writer、Calc、Impress 组件。桌面进程使用的系统 Python 需要 `uno`、Pillow 的 X11 抓屏支持和 requests。Debian 系统可安装 `python3-uno`、`python3-pil` 和 `python3-requests`。评分解释器单独创建。硬件模型服务仍使用原来的厂商环境。

```bash
git clone --no-checkout https://github.com/xlang-ai/OSWorld.git osworld
git -C osworld checkout --detach c357695dc49cef6aef5c9fd80fd47e3dcc65764d
python app/files.py libreoffice_writer libreoffice_calc libreoffice_impress
python -m venv "$T/cache/score"
export SCORE_PY="$T/cache/score/bin/python"
"$SCORE_PY" -m pip install -r requirements-score.txt
export DESK_PY=/usr/bin/python3
export DESK_OFFICE=/usr/bin/soffice
export LAB_UID=54193
export LAB_DISPLAY=:157
python tools/desktop.py stage
```

`stage` 在容器内以管理权限创建专用工作区。选用空闲的非零 UID、空闲的 DISPLAY 以及可从该用户遍历到的工作路径。准备阶段核对任务清单、每个初始附件和配置的 SHA256。初始文件只复制到工作区，原始任务库、评分材料、模型、日志和输出记录另行隔离。桌面进程降权后运行，使用独立的 Xauthority 和 LibreOffice 配置。使用新建的工作目录，不宜从个人桌面或生产办公环境直接启动。

### 8.2　执行桌面任务的同服务对照

先用新工作区完成 8.1 节的准备。下面以第 2 张设备卡和本机空闲的 38101、38102 端口为例。选择与环境匹配的设备编号和端口。`--dry-run` 列出操作而不占用设备。

```bash
python -B tools/office20.py verify --card 2 --port 38101 --dry-run
python -B tools/office20.py verify --card 2 --port 38101
```

`verify` 在一套服务内对照逐次执行与缩图后按条件恢复连续执行。每轮只启动一个服务，两个条件按文件交叉运行。这一组共 364 次文件尝试。完整轨迹和实际写回文件在本次工作区的 `app/desk/out`。运行程序依次调用文件评分、执行账目核对、工具反馈归类、四项文件回读和独立复评，再从原始回执核对恢复条件。

| 试验 | 服务权重目录 | 处理方式 | 每轮尝试 |
|---|---|---|---:|
| `field` | `HYBRID` | 逐次执行、按对象确认、常规画面缩至 640 像素 | 273 |
| `second` | `MIDDLE` | 同一套三种方式 | 273 |
| `resume` | `HYBRID` | 逐次执行、按对象确认、原图确认后恢复连续执行、再缩图 | 364 |
| `renew` | `MIDDLE` | 同一套四种方式 | 364 |
| `verify` | `HYBRID` | 逐次执行和最后一项设置 | 182 |
| `guard` | `HYBRID` | 逐次执行、可重复恢复、限制恢复 | 273 |

```bash
python -B tools/office20.py field --card 2 --port 38101
python -B tools/office20.py second --card 4 --port 38103
python -B tools/office20.py resume --card 6 --port 38105
python -B tools/office20.py renew --card 4 --port 38107
python -B tools/office20.py guard --card 4 --port 38109
```

`guard` 使用独立次序，保留原有的两种方式，并增加 `_safe`。选择、复制页面等操作不授予后续连续执行许可。发生回退后，只有显示页面或对已有目标直接操作并得到确认，才可能开放一次连续执行。实际规则见 `桌面独立对照/app/guarded20.py`。这次机会在发送请求时使用，即使回复未能解析也不会补发。

同一工作目录可依次执行不同试验。若要在不同设备上复现两轮，分别使用 `--rounds A` 和 `--rounds B`，后者的端口是传入参数加 1。原测量为每轮建立独立工作区、独立 UID 和 DISPLAY，A、B 轮分开运行。多轮共用同一目录时按次序启动，避免同时修改同一工作区中的程序和桌面。已有结果不会由下一次重复测量覆盖。

服务具有 24576 个 token 的上下文上限、8192 个 token 的调度预算和 4 个并发位置。每个桌面同一时刻只发出一个请求。进程内图像处理缓存容量为 0。每次文件尝试使用独立的 cache salt。每次回答最多 384 个 token，每项文件任务最多 12 个动作位置。回退、失败回复和格式错误都消耗预算。模型请求和执行工具的时间在实际尝试中计入，验证程序重读文件的耗时不重复加到第一次判分时间里。

### 8.3　复测相同截图上的请求耗时

在刚完成 `second` 的 A 轮并且仍然保留全部首屏的工作区运行。程序先将 91 张首屏与逐题记录中的图像摘要配对，再预热同一套服务的三档图宽。首屏比较只要求固定输出 16 个 token，两次观测次序相反。

```bash
python -B tools/frame20.py frameA --card 4 --port 38204
python -B tools/frame20.py frameB --card 5 --port 38205
python -B tools/frame20.py frameSmallA --card 10 --port 38210
python -B tools/frame20.py frameSmallB --card 11 --port 38211
```

逐次结果保存在 `raw/frame*/frames.jsonl`，运行前后的计数器另存在 `verified.json`。请求首段按客户端收到第一段非空文字计，读完按流结束计。该试验只判断相同图像在不同宽度下的处理时间，不给文件计分。

### 8.4　前期文件对照和复评分

```bash
python -B tools/desktop.py proof --cards 12
python -B tools/desktop.py watch --cards 12
python -B tools/reference20.py transfer --card 12
python -B tools/reference20.py cross --card 12
python -B tools/reference20.py flex --card 12
python -B tools/reference20.py scope --card 12
```

`proof`、`watch` 分别重做两类应用的动作对照与文件检查。`transfer` 使用 35 个演示文稿任务。`cross`、`flex` 和 `scope` 保留原始测量清单中同一端口的逐次执行与交互调整两组及其相对次序，工作区只启动一个推理实例。原始完整清单与其余的历史观测仍可在 `raw` 中查到。每次复测从头打开原件，其他处理方式不参加统计。

在保留从执行开始直到写回文件的工作目录内，可以再次运行独立检查。`--pattern` 可以重复使用，多组结果分开计分。`--save` 使用当前尚不存在的文件名。

```bash
"$SCORE_PY" -B app/rescore.py --pattern 'verifyA_*' --pattern 'verifyB_*' --save raw/desktop/independent.json
```

切回本文件所在目录，可重建请求计数、各组分项、文件与轨迹摘要、配对时长和得分。详见[桌面独立对照说明](桌面独立对照/README.md)。

```bash
python -B 桌面独立对照/tools/audit20.py --json
python -B 桌面独立对照/tools/test20.py
python -B tools/omit.py > 逐题剔除复算.csv
```

## 9　复核时需要保留的条件

1. 同一对照内记录服务版本、检查点、卡组、输入摘要、输出长度、并发、预热和缓存状态。吞吐表以相同工作量的输出 token 和墙钟时间为依据。自然结束的答题用时只用于检查回答行为。
2. 首次启动、首个请求和稳定服务的时间分别测量。若服务在就绪前退出，保留失败目录、日志和参数，再以新进程重做。不要把这次尝试记成一次零耗时成功。
3. OSWorld 的任务完成速度取相同交付量的总时长比。另列每次都成功的任务、所有尝试的通过数与单位时间交付量。不同的模型输出、桌面字体和文件过滤器会改变动作序列，即使参数一致也可能有多项得分互换。
4. 本目录记录的是所列节点上的工程对照。技术规范书另要求的采购方首次测试数据、指定运行环境和现场核验需单独留档。在相同任务上多次调试所得的成绩仅对应所列任务范围。
