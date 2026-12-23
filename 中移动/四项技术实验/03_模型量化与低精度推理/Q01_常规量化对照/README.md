# Q01　常规量化对照

以同卡 BF16 为参照，分别切换权重、KV Cache 和混合配置。常规 INT4 在 C-Eval 上从 1106 题降到 1093 题，相对损失 1.175%，八路吞吐下降 45.14%。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[worker.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/worker.py) · [weights.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/weights.py) · [lowbit.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/lowbit.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[ref10](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref10) · [q810](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/q810) · [q410](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/q410) · [mix10](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/mix10) · [rot10](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/rot10) · [joint10](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/joint10)

可重新计算的明细包括 [score.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/score.csv)、[qualification.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/qualification.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [常规量化相对未量化模型的吞吐变化与 C-Eval 答对题数](results/Q01_01.csv)　derived/qualification.csv · derived/score.csv
