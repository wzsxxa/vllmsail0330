# M02　张量并行切分

按头和通道检查切分边界，比较各 rank 本地矩阵形状及补齐量。理论乘加量和实际时延分别记录。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[splitio.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/splitio.py) · [layoutworker.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/layoutworker.py) · [realmlp.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/realmlp.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory) · [split](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/split) · [nat4x4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/nat4x4) · [nat4x8](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/nat4x8) · [nat8x4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/nat8x4) · [p2x10a1](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/p2x10a1) · [p2x4a1](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/p2x4a1) · [p2x6a2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/p2x6a2) · [p2x8a1](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/p2x8a1) · [q_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/q_ref) · [s_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_ref) · [t_b45](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/t_b45) · [t_pair45](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/t_pair45)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 6 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [两类 Attention 层和 FFN 的权重矩阵切分](results/M02_01.csv)　inventory/hybrid.json · hybrid_tensors.jsonl · layoutworker.py
- [FFN 的局部计算量与归约之前的输出大小](results/M02_02.csv)　inventory/hybrid.json · hybrid_tensors.jsonl · 仅矩阵乘加，输出大小按隐藏宽度计算
- [TP2 时组合投影逐段取值和直接等分的差异](results/M02_03.csv)　inventory/hybrid.json · hybrid_tensors.jsonl · splitio.py · in_proj_qkv.weight
- [八张卡按三种方式分组后逐卡读取 Q、K、V 分片的核对结果](results/M02_04.csv)　inventory/*_check.json · p2x4a1 p2x6a2 p2x8a1 p2x10a1 nat4x4 nat4x8 nat8x4 · layoutcheck.py
- [按原文件切分的文本权重与实际模型加载占用](results/M02_05.csv)　inventory/hybrid.json · hybrid_tensors.jsonl · s_ref t_b45 q_ref · service.log
- [各并行度下本地投影的行数与额外存储估算](results/M02_06.csv)　inventory/hybrid.json · hybrid_tensors.jsonl · t_pair45/pair_*.json
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
