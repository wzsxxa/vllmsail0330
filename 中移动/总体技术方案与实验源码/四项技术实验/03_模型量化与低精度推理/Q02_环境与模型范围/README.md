# Q02　环境与模型范围

按检查点摘要、引擎版本和调度参数确认对照关系。记录输入和输出长度、任务规模、统计字段和设备编号。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[model_id.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/model_id.py) · [artifact.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/artifact.py) · [reproduce.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/reproduce.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[environment.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/environment.json) · [checkpoint_hybrid.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/checkpoint_hybrid.json) · [checkpoint_dense.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/checkpoint_dense.json) · [ce_sources.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ce_sources.json) · [weight.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/weight.jsonl) · [conversion.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/fit4/conversion.json) · [capture](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/capture) · [cal](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/cal)

可重新计算的明细包括 [inventory.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/inventory.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [推理环境、模型结构与服务参数](results/Q02_01.csv)　results/environment.json · derived/inventory.csv
- [纳入权重量化的投影及其参数占比](results/Q02_02.csv)　results/weight.jsonl · results/fit4/conversion.json
- [模型中间数据的采集内容与序列编号](results/Q02_03.csv)　scripts/capture.py · results/capture · results/cal
- [门控与上投影合并后 INT4 存储与计算所用的形状](results/Q02_04.csv)　scripts/weights.py · scripts/lowbit.py
