# S07　DSpark整块预测

在相同目标模型下比较整块预测与逐步起草。保留三套自训预测头，训练集命中与换提示后的吞吐分别列出。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[block.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/block.py) · [latent.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/latent.py) · [fitblock.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/fitblock.py) · [teacher.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/teacher.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[train](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/train) · [s_ds27](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_ds27) · [s_b3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_b3) · [s_k2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_k2) · [d_blk](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_blk) · [d_gate](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_gate) · [d_k1](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_k1) · [d_orig](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_orig) · [d_plain](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_plain) · [d_sync](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_sync) · [s_k3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_k3) · [models](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/models)

预测头分别为 [block_markov.pt](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/models/block_markov.pt)、[block_plain.pt](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/models/block_plain.pt)、[block_token.pt](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/models/block_token.pt)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 5 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [同一主模型两种预测方式在五类任务中的表现](results/S07_01.csv)　s_b3 s_k2 s_ds27 · regular 512/128 · style
- [主模型接入原生预测头与并行预测器的资源和吞吐](results/S07_02.csv)　s_b3 s_k2 s_ds27 · regular · service.log
- [小型并行预测器的数据划分与监督窗口](results/S07_03.csv)　train/teacher · train/markov · train/extract
- [三种预测结构在独立测试请求中的连续命中数](results/S07_04.csv)　train/token · train/plain · train/markov · test
- [同一预测器改变 Markov 项系数后的连续命中](results/S07_05.csv)　train/markov · test · weight
- [连续置信度筛选对测试窗口的影响](results/S07_06.csv)　train/markov · test · curve
- [新工单请求中的并行预测与服务吞吐](results/S07_07.csv)　d_orig d_sync d_k1 d_plain d_blk d_gate · domain
- [更换提示与输出任务后的单路服务吞吐](results/S07_08.csv)　d_orig d_k1 d_plain d_blk d_gate · regular 512/128 · style
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
