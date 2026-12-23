# A05　优先级与连续批处理

固定到达序列和在途位置，改变短请求连续入场上限。分别对照短请求等待、长请求完成时间和总吞吐。

按请求、输入长度、并发和复用方式区分组别。服务时延和最终任务交付时间使用不同计时起止点。

## 实现与输入

[queues.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/queues.py) · [tracesched.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/tracesched.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[fifo6](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/fifo6) · [fifo7](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/fifo7) · [prio6](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/prio6) · [prio7](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/prio7) · [fair15](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/fair15) · [shares15](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/shares15)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 7 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [各组 16 条长短请求在两种接纳方式下的处理结果](results/A05_01.csv)　fifo6 fifo7 prio6 prio7 · admission · queues.py · burst
- [6 号设备按到达先后处理时用户等待时间的不同起点](results/A05_02.csv)　fifo6 fifo7 prio6 prio7 · admission · queues.py · fifo6 · burst
- [两组输入中四条紧急请求的到达时机与处理工作量](results/A05_03.csv)　fifo6 fifo7 prio6 prio7 · admission · queues.py
- [普通与紧急请求混合到达时的等待和交付时间](results/A05_04.csv)　fifo6 fifo7 prio6 prio7 · admission · queues.py · fifo6 prio6
- [两张卡倒置启动顺序后紧急请求首次响应和整批吞吐](results/A05_05.csv)　fifo6 fifo7 prio6 prio7 · admission · queues.py · decode prefill
- [短请求连续进入时不同处理方式下的首次响应](results/A05_06.csv)　fair15 · quota.jsonl · quota.py
- [保持四个在途位置时改变短请求连续入场数的复测](results/A05_07.csv)　shares15 · shares.jsonl · shares.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
