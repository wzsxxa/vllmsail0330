# S05　独立草稿验证

固定目标模型，改变草稿长度，核对逐步接收数、主模型验证次数和服务时间。保留不兼容时的启动日志。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[draft_pad.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/draft_pad.py) · [measure.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/measure.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[d15](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d15) · [d_k1](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_k1) · [d_k3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_k3) · [d_mismatch](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_mismatch) · [tr_d](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/tr_d) · [tr_k3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/tr_k3) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory) · [tr_blk](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/tr_blk) · [tr_k1](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/tr_k1)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 5 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [独立草稿接入时检查的 ID 范围与矩阵行数](results/S05_01.csv)　inventory/draft.json · draft_pad.py
- [独立草稿长度变化对六组请求的影响](results/S05_02.csv)　d15 d_k1 d_k3 · regular
- [单路短请求中独立草稿的提议量和各位置接收量](results/S05_03.csv)　d_k1 d_k3 · regular · delta
- [全 Attention 对照模型单轮执行的设备耗时](results/S05_04.csv)　tr_d tr_k1 tr_k3 tr_blk · steps_0 前四组报告请求的第 2 至 4 组
- [独立草稿在不同类型任务上的接收量与输出吞吐](results/S05_05.csv)　d15 d_k1 d_k3 · style
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
