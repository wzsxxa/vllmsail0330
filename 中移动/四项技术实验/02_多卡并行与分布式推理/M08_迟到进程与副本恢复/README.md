# M08　迟到进程与副本恢复

分别记录人为延迟和副本退出期间的请求去向、在途请求及恢复用时。受影响时间段单列。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[late.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/late.py) · [withdraw13.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/src/withdraw13.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[mlp](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/mlp) · [routes](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/routes) · [fault](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/fault) · [fault](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/fault) · [routes](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/routes)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [一次在 rank 0 推迟 5 ms 的四卡归约记录](results/M08_01.csv)　mlp/hold4_r*.jsonl · late.py · pause=5 rep=0
- [四卡轮换引入等待时三种定位方法命中的次数](results/M08_02.csv)　mlp/hold4_r*.jsonl · late.py
- [在提交请求之前遇到失效入口时的逐批交付记录](results/M08_03.csv)　多卡独立对照/raw/routes/new22_fail · router.py
- [两个双卡副本实际退出和恢复时的服务表现](results/M08_04.csv)　多卡独立对照/raw/fault/ms22.jsonl · withdraw13.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
