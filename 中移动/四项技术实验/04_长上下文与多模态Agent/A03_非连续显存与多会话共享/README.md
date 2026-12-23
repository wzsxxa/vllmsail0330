# A03　非连续显存与多会话共享

按会话追踪物理块的分配、引用和释放，在不同提交顺序下复查输出一致性。单独保留关闭跨批复用的对照。

按请求、输入长度、并发和复用方式区分组别。服务时延和最终任务交付时间使用不同计时起止点。

## 实现与输入

[poolbench.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/poolbench.py) · [tracesched.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/tracesched.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[pool6](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/pool6) · [poolk6](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/poolk6) · [poolaudit_opt](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/poolaudit_opt) · [poolaudit_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/poolaudit_ref) · [seqbig](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/seqbig) · [seqcompact](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/seqcompact)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 7 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [固定 2 GiB 预算时两种 KV Cache 的实际分组与分配](results/A03_01.csv)　pool6 poolk6 · allocation.json · runner.json · poolbench.py · tracesched.py · service.log
- [首条 6800 个 token 的请求在调度时使用的物理编号](results/A03_02.csv)　pool6 poolk6 · allocation.json · runner.json · poolbench.py · tracesched.py · events · pool6/pg00_00_00
- [三个分支共享前缀时最后一块的独占关系](results/A03_03.csv)　pool6 poolk6 · allocation.json · runner.json · poolbench.py · tracesched.py · events · pool · pg00_04_*
- [十个连续阶段的批次复用量与客户端耗时](results/A03_04.csv)　pool6 poolk6 · allocation.json · runner.json · poolbench.py · tracesched.py · events · pool
- [两种压力负载中的抢占次数和请求完成时间](results/A03_05.csv)　pool6 poolk6 · allocation.json · runner.json · poolbench.py · tracesched.py · events · pool
- [三轮显存压力试验完成后核对分配记录与服务计数](results/A03_06.csv)　pool6 poolk6 · allocation.json · runner.json · poolbench.py · tracesched.py · events · pool
- [更换物理卡后按原顺序重做压力试验并核对输出摘要](results/A03_07.csv)　pool6 poolk6 poolaudit_ref poolaudit_opt · pool · events · tools/paired.py
- [关闭跨批复用后相同输入在不同提交顺序下的输出一致数](results/A03_08.csv)　seqbig seqcompact · replay · events · src/replaypool.py · env/replaypool.sh
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
