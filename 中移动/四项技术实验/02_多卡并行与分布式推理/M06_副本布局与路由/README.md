# M06　副本布局与路由

同样八张卡比较单个 TP8 和两个 TP4，核对请求分布、会话命中与慢请求。拆组的收益与同组归约收益使用不同对照。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[router.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/src/router.py) · [topology13.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/src/topology13.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[routes](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/routes) · [ms44a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms44a) · [ms44a_1](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms44a_1) · [md2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/md2) · [md4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/md4) · [md8](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/md8) · [ms8b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8b) · [mt2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mt2) · [mt4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mt4) · [routes](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/routes)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [八张物理卡之间的互联标记和组内连通情况](results/M06_01.csv)　多卡独立对照/raw/topology.txt · separated.json · connected.json · topology13.py
- [35 种四卡分组中含有不同数量组内 SYS 设备对的方案数](results/M06_02.csv)　多卡独立对照/raw/topology.txt · separated.json · connected.json · topology13.py
- [每个实例上限均为 16 条时八张卡的三种分组结果](results/M06_03.csv)　routes/nat8x_steady · nat4x_steady · p2x_steady
- [同时提交 32 条请求时调整单实例序列上限的对照](results/M06_04.csv)　routes/nat8x_steady · routes/max8x4_steady · nat4x_steady · p2x_steady
- [两组 TP2 处理相同长度组合时的整批吞吐与请求完成时延](results/M06_05.csv)　多卡独立对照/raw/routes/new22_mixed · new22_skew · router.py
- [八个会话各发起四轮请求时的前缀复用和整批吞吐](results/M06_06.csv)　多卡独立对照/raw/routes/new22_affinity · router.py
- [同一双副本服务中默认分配和优先返回原组的四轮输出吞吐](results/M06_07.csv)　多卡独立对照/raw/md2、md4、md8 · native.jsonl · native13.py
- [相同四批问题分别允许和隔离跨轮复用时的结果](results/M06_08.csv)　多卡独立对照/raw/md2、md4、md8 · native.jsonl · native13.py · cold.jsonl
- [在八张卡上固定每组输入量后逐轮交换会话位置的影响](results/M06_09.csv)　多卡独立对照/raw/md2、md4、md8 · native.jsonl · native13.py
- [在六位数查表任务中逐题比较读数和完整回答](results/M06_10.csv)　多卡独立对照/raw/md2、md4、md8 · native.jsonl · native13.py
- [同一批查表问题交给一个 TP 实例或两个数据并行副本](results/M06_11.csv)　多卡独立对照/raw/md2、md4、md8 · native.jsonl · native13.py · mt2、mt4、ms8b · one.jsonl
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
