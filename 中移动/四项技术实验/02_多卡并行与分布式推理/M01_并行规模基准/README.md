# M01　并行规模基准

固定输入、输出和并发，按设备数核算每卡吞吐。每卡效率与整组吞吐分别反映通信代价和交付能力。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[host.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/host.py) · [measure.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/measure.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[s_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_ref) · [t_b45](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/t_b45) · [q_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/q_ref) · [oct4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/oct4) · [c23](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/c23) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory) · [pc23](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/pc23) · [q_b12](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/q_b12) · [q_pipe](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/q_pipe) · [t_b67v](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/t_b67v) · [t_pp67](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/t_pp67)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 6 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [原版 vLLM 增加 TP 卡数后同批请求的输出吞吐](results/M01_01.csv)　s_ref t_b45 q_ref oct4 · runner.json · service.log · regular
- [相同输入和输出长度下各组服务的客户端时延](results/M01_02.csv)　s_ref t_b45 q_ref oct4 · runner.json · service.log · regular
- [卡数相同时改变切分或通信设置的结果](results/M01_03.csv)　t_b67v t_pp67 q_b12 q_pipe · regular · c23 pc23 · strong
- [多卡推理测量条件及各项试验的固定因素](results/M01_04.csv)　inventory/platform.json · host.py · measure.py · quality.py · late.py · withdraw13.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
