# M04　本地分片加载

对照原始检查点和本地分片。核算首次制作成本、启动用时、张量一致性和答案差异，避免只统计重复启动收益。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[splitio.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/splitio.py) · [localstore.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/localstore.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[split](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/split) · [orig23a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/orig23a) · [local23a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/local23a) · [local23b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/local23b) · [orig23b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/orig23b) · [lean14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/lean14) · [make23](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/make23) · [plain14r](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/plain14r)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 6 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [按张量或整层归属确定每张卡的读取范围](results/M04_01.csv)　split/tp45 · split/tp48 · split/pp45 · rt*.jsonl · splitio.py
- [三条分片路径从开始处理到最后一张卡完成的耗时](results/M04_02.csv)　split/tp45 · split/tp48 · split/pp45 · rt*.jsonl · splitio.py
- [分片和传输阶段的设备临时空间与主机开销](results/M04_03.csv)　split/tp45 · split/tp48 · split/pp45 · rt*.jsonl · splitio.py
- [各卡缓冲区校验及首次制作本地连续分片的成本](results/M04_04.csv)　split/tp45 · split/tp48 · split/pp45 · rt*.jsonl · splitio.py
- [原始分片与双卡专用分片的四次真实服务启动](results/M04_05.csv)　orig23a local23a local23b orig23b make23 · test · service.log · runner.json · split/state2.json
- [两种实际装载改动前后的逐题答案和完整输出对照](results/M04_06.csv)　plain14r lean14 orig23a local23a · ceval_screen · gsm_screen
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
