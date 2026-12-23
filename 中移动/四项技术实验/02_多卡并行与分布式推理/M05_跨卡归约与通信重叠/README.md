# M05　跨卡归约与通信重叠

用同一组设备测消息大小、线程块和投影重叠。按并发和拓扑选择路径，保留调参前的负向样本。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[fabric.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/fabric.py) · [direct.cu](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/src/direct.cu) · [parallel13.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/src/parallel13.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[comm](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/comm) · [mlp](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/mlp) · [micro13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/micro13) · [mp2a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mp2a) · [mp2d](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mp2d) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory) · [sys215](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/sys215) · [t_b45](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/t_b45) · [changes13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/changes13) · [ms4f](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4f) · [ms4k](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4k) · [ms4u](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4u) · [ms8d](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8d) · [ms8k](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8k)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [相同消息大小下不同通信组的 AllReduce 耗时](results/M05_01.csv)　comm/ · c89 c810 c1011 c215 c8910 c8109 c811 · fabric.py · inventory/topology.json
- [同一组四卡在不同集合通信操作上的实测开销](results/M05_02.csv)　comm/ · c89 c810 c1011 c215 c8910 c8109 c811 · fabric.py · inventory/topology.json
- [原版 TP2 在两对设备上的吞吐与后续输出间隔](results/M05_03.csv)　t_b45 sys215 · regular · inventory/topology.json
- [四卡一次归约多段数据所节省的派发与新增的搬运](results/M05_04.csv)　comm/ · c89 c810 c1011 c215 c8910 c8109 c811 · fabric.py · inventory/topology.json
- [四卡归约和独立矩阵计算的串行与异步排布](results/M05_05.csv)　comm/ · c89 c810 c1011 c215 c8910 c8109 c811 · fabric.py · inventory/topology.json
- [主模型第一层 FFN 在四组独立输入上的执行耗时](results/M05_06.csv)　mlp/rev2 · mlp/rev4 · realmlp.py
- [各张卡上分组计算的数值与两种参照的差异](results/M05_07.csv)　mlp/rev2 · mlp/rev4 · realmlp.py
- [相同输入下独立归约的组内一致性和精度对照](results/M05_08.csv)　mlp/order4 · mlp/order2 · precision.py
- [四卡改变求和方式后处理四组输入的设备时间](results/M05_09.csv)　mlp/order4 · mlp/order2 · precision.py
- [图内连续归约时不同并行度下的单次设备耗时](results/M05_10.csv)　多卡独立对照/raw/micro13/in2、in4、in8 · micro13.py · direct.cu
- [双卡服务只替换短消息归约时的端到端结果](results/M05_11.csv)　多卡独立对照/raw/mp2a mp2d · base.jsonl · parallel13.py · mpworker.py · peer_*.json
- [组间无 ICN 直连时两种写入方式与原归约的设备耗时](results/M05_12.csv)　多卡独立对照/raw/micro13/out4、stage4、out8、stage8 · direct.cu · staged.cu
- [相同卡组内改变每个线程块的线程数后单次分片归约的耗时](results/M05_13.csv)　多卡独立对照/raw/micro13/tile* · staged.cu · tune13.py · changes13
- [线程块数上限与每块线程数对分片归约的共同影响](results/M05_14.csv)　多卡独立对照/raw/micro13/tile* · staged.cu · tune13.py · changes13 · more* · refine13.py
- [同一套八卡归约库在独立校验和两次加载服务时的结果](results/M05_15.csv)　多卡独立对照/中断现场/ms8k_cap192 · raw/ms8k · raw/changes13/optimized8 · capture13.py
- [各服务捕获计算图时实际使用两种实现的行数](results/M05_16.csv)　多卡独立对照/raw/ms4k、ms4u、ms4f、ms8d、ms8k · peer_*.json · mpworker.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
