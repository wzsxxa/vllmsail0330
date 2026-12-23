# Q08　长输入Prefill

在相同调度上限下分别检查分块、整数矩阵库与固定输出。32768 输入和 64 输出的单路增幅为 35.795%，只适用于对应负载。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[vendor.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/vendor.py) · [groupmm.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/groupmm.py) · [adaptive.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/adaptive.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[nref7](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/nref7) · [n7](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/n7) · [nref10](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/nref10) · [n10](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/n10) · [nref11](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/nref11) · [n11](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/n11) · [xltune](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/xltune) · [xlt3](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/xlt3) · [vendor.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/vendor.jsonl) · [mixgrid.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/mixgrid.jsonl) · [groupmm.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/groupmm.jsonl)

可重新计算的明细包括 [kernel_match.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/kernel_match.csv)、[throughput.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/throughput.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [固定生成 64 个 token 时达到吞吐提升 20% 所需节省的时间（ms）](results/Q08_01.csv)　derived/throughput.csv · derived/profiles.csv
- [4608 行门控与上投影的整数 GEMM 分块试验](results/Q08_02.csv)　results/mixgrid.jsonl · derived/throughput.csv
- [各项改动相对同卡未量化模型的吞吐增幅与最长输入下的吞吐量](results/Q08_03.csv)　derived/throughput.csv
- [敏感投影的分组数量、校准通过数与下投影计算时间](results/Q08_04.csv)　results/groupmm.jsonl · derived/throughput.csv
- [32768 行输入时两种 INT8 投影实现的用时与 INT32 临时张量大小](results/Q08_05.csv)　results/vendor.jsonl · derived/kernel_match.csv
- [固定两项尺度时乘法顺序导致 BF16 输出不同的全部样例](results/Q08_06.csv)　derived/rounds.csv
- [采用设备整数库后各档长输入的单路输出吞吐量与 TTFT](results/Q08_07.csv)　derived/qualification.csv
