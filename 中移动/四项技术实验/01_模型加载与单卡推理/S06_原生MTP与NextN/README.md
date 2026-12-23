# S06　原生MTP与NextN

逐档增加预测步数，对照每轮生成开销和实际接收量。单路与并发分开看，候选更多时开销也会增加。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[cworker.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/cworker.py) · [timeworker.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/timeworker.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[s_b3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_b3) · [s_k1](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_k1) · [s_k2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_k2) · [s_k3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_k3) · [s_k4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_k4) · [s_f2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_f2) · [s_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_ref) · [tr_b2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/tr_b2) · [tr_join](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/tr_join) · [tr_m](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/tr_m)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 5 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [原生预测头候选数量与可用容量的关系](results/S06_01.csv)　s_b3 s_k1 s_k2 s_k3 s_k4 · regular · service.log
- [主模型单路短请求中候选的连续接收情况](results/S06_02.csv)　s_k1 s_k2 s_k3 s_k4 · regular · delta
- [代码请求在不同并发与候选数下的输出吞吐](results/S06_03.csv)　s_b3 s_k1 s_k2 s_k3 s_k4 · group
- [输入类型对两步原生预测的影响](results/S06_04.csv)　s_ref s_f2 · style
- [主模型每轮设备用时与候选生成开销](results/S06_05.csv)　tr_b2 tr_m tr_join · steps_0 第 2 至 4 组
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
