# Q03　INT4精度与尺度重估

分组从 64 缩到 32 后相对损失仍为 1.98%。加入输入通道缩放并按激活权重迭代重估 scale，主测从 1107 题变为 1101 题，相对损失 0.542%，复测 0.723%。各阶段按各自 BF16 配对。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[aware4.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/aware4.py) · [refit4.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/refit4.py) · [groupfit.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/groupfit.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[q410](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/q410) · [ref10](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref10) · [ref15](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref15) · [g32](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/g32) · [ref11](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref11) · [aware](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/aware) · [ref10b](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref10b) · [fit4](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/fit4) · [ref2](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref2) · [fit2](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/fit2) · [calibration.safetensors](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/calibration.safetensors) · [aware.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/aware.jsonl) · [refit4.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/refit4.jsonl) · [margin.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/margin.jsonl) · [boundary.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/boundary.jsonl) · [weight.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/weight.jsonl) · [groupfit.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/groupfit.jsonl) · [groupcheck.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/groupcheck.jsonl) · [reload.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/reload.json) · [conversion.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/fit4/conversion.json)

可重新计算的明细包括 [score.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/score.csv)、[groups.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/groups.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [原始输出前两位的差距与量化后最大分量换位的关系](results/Q03_01.csv)　results/margin.jsonl
- [INT4 编码对全零组、极小值及正负常量的恢复结果](results/Q03_02.csv)　results/boundary.jsonl
- [同一批逻辑矩阵采用不同 INT4 组长时的存储量与输出误差](results/Q03_03.csv)　results/weight.jsonl · derived/groups.csv
- [将 INT4 量化上限设为各组峰值的 90% 后不同投影的变化](results/Q03_04.csv)　results/groupfit.jsonl · results/groupcheck.jsonl
- [固定每组 32 项时各类 INT4 投影的平均输出相对误差](results/Q03_05.csv)　results/refit4.jsonl · results/aware.jsonl
- [各 INT4 权重配置在 C-Eval 验证集上的逐题对照](results/Q03_06.csv)　derived/score.csv
- [第 3 层六类量化投影保存与读回结果（文件大小及头部均以字节计）](results/Q03_07.csv)　results/reload.json · scripts/artifact.py
- [目标权重的编码、缩放系数及转换开销](results/Q03_08.csv)　derived/groups.csv · results/fit4/conversion.json
