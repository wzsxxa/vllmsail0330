# S03　计算图与静态地址

比较图回放、即时执行及预热方式。把地址固定带来的显存增量与单次回放耗时一并核对。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[cworker.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/cworker.py) · [workbench.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/workbench.py) · [timeworker.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/timeworker.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[g13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/g13) · [e13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/e13) · [gw13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/gw13) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 5 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [图执行设置对服务启动各阶段的影响](results/S03_01.csv)　g13 e13 gw13 · runner.json 和 service.log
- [图执行与 Eager 在不同负载下的输出吞吐](results/S03_02.csv)　g13 e13 gw13 · regular
- [残差与 RMSNorm 在普通执行下的单次用时](results/S03_03.csv)　inventory/micro_norm
- [固定目标地址时的显存增量和图回放时间](results/S03_04.csv)　inventory/micro_norm
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
