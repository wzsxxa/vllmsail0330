# Q04　INT8算子与自适应派发

按输入行数比较融合点积、反量化和 INT8 矩阵乘法。检查不同形状的切换代价，INT4 多路结果见 Q10。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[adaptive.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/adaptive.py) · [intmm.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/intmm.py) · [lowbit.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/lowbit.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[adapt](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/adapt) · [adapt2](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/adapt2) · [ref14](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref14) · [rep8](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/rep8) · [intmm.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/intmm.jsonl) · [groupmm.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/groupmm.jsonl) · [mixgrid.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/mixgrid.jsonl) · [micro.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/micro.jsonl) · [nibble.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/nibble.jsonl)

可重新计算的明细包括 [throughput.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/throughput.csv)、[profiles.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/profiles.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [单行输入下不同权重恢复方式的设备用时（μs）](results/Q04_01.csv)　results/micro.jsonl · results/nibble.jsonl
- [同一份 INT8 权重在两种输入精度下的投影输出相对误差](results/Q04_02.csv)　results/intmm.jsonl · scripts/adaptive.py
- [每个 Decode 步骤中各类 kernel 的事件数和累计时间（ms）](results/Q04_03.csv)　derived/profiles.csv
- [输入、输出各 128 个 token 时不同 INT8 实现相对各自同卡对照的吞吐变化](results/Q04_04.csv)　derived/qualification.csv
- [常规推理中各输入规模的权重恢复与计算方式](results/Q04_05.csv)　scripts/adaptive.py · scripts/lowbit.py
