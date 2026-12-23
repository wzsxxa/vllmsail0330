# A02　流式交付与前缀复用

固定提示与输出摘要，分别改变流式读取、历史长度和共享前缀边界。复用量由实际命中记录确定。

按请求、输入长度、并发和复用方式区分组别。服务时延和最终任务交付时间使用不同计时起止点。

## 实现与输入

[wire.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/wire.py) · [anchor.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/anchor.py) · [buffer.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/buffer.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[wire14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/wire14) · [wirek14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/wirek14) · [wiren14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/wiren14) · [branch3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/branch3) · [branchk3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/branchk3)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 7 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [连续流按单字节与分块读取时服务端和客户端的时间](results/A02_01.csv)　wire14/wire.jsonl · wire.py · same prompt and output digests
- [读取方式改变前后 64 个输出 token 的到达节奏](results/A02_02.csv)　wire14/wire.jsonl · wire.py · same prompt and output digests
- [统一按块接收且不命中历史前缀时的长输入完整复测](results/A02_03.csv)　wire14 wirek14 wiren14 · context · wire.py
- [输入相同时引擎实际复用量与第一次响应的等待](results/A02_04.csv)　wiren14 wire14 wirek14 · prefix.jsonl · wire.py · sessions.py
- [输入 8192 个 token 时改变一个位置后的服务端命中和等待](results/A02_05.csv)　wiren14 wire14 wirek14 · prefix.jsonl · wire.py · sessions.py
- [两种 KV Cache 下 24 次原文重访按实际输入量汇总](results/A02_06.csv)　wiren14 wire14 wirek14 · prefix.jsonl · wire.py · sessions.py
- [在第一次完整处理前保存不同位置的前缀对三次访问的影响](results/A02_07.csv)　branch3 branchk3 · branch · anchor.py · buffer.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
