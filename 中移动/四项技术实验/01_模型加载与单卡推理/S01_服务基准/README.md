# S01　服务基准

固定返回 token 数，分开统计 TTFT、TPOT 和吞吐。任务得分另测，避免把提前停止算成提速。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[measure.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/measure.py) · [quality.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/quality.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[s_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_ref) · [g13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/g13) · [e13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/e13) · [d15](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d15) · [d_k3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d_k3) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory) · [s_k3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_k3) · [s_k4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_k4) · [s_pair2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_pair2)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 4 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [未改动的 vLLM 在不同请求长度和并发量下的表现](results/S01_01.csv)　s_ref/regular
- [四次局部改动对输出吞吐的影响](results/S01_02.csv)　g13 e13 d15 d_k3 s_k3 s_k4 s_ref s_pair2 · regular
- [性能对照的共同条件与单独设置](results/S01_03.csv)　inventory/platform.json · s_ref/runner.json · measure.py · quality.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
