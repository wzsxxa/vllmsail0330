# S02　权重解析与加载

逐分片对齐张量区间、索引长度和实际字节数，比较逐张量读与双缓冲读。仅有索引或分片头的模型不能作为启动成功的证据。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[checkpoint.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/checkpoint.py) · [guard.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/guard.py) · [readrun.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/readrun.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 5 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [同一权重包内各部分的存储规模](results/S02_01.csv)　inventory/hybrid.json
- [分片索引与张量头部的解析开销](results/S02_02.csv)　inventory/hybrid.json · inventory/dense.json
- [加载前检查对小型构造样本的判定](results/S02_03.csv)　inventory/guard.json · guard.py
- [固定 64 MiB 分段上限时的权重读取和传输](results/S02_04.csv)　inventory/load_hybrid
- [双缓冲分段大小与两种模型的传输速度](results/S02_05.csv)　inventory/load_hybrid · inventory/load_dense
- [四套大规模检查点的索引和分片头核对结果](results/S02_06.csv)　inventory/{dense235, experts355, experts671, experts1000} · 模型索引 · guard
- [索引总量字段与实际张量区间的对照](results/S02_07.csv)　inventory/*_guard.json · inventory/*.json
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
