# Q05　KV Cache编码误差

固定查询，对比旋转、码本、范数修正和分组设置。局部输出相对误差与任务相对失分使用不同分母。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[kv_eval.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/kv_eval.py) · [rotate.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/rotate.py) · [bins.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/bins.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[kv.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/kv.jsonl) · [codebook.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/codebook.json) · [bins.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/bins.jsonl) · [rotcheck.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/rotcheck.jsonl) · [value_edges.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/value_edges.json)

可重新计算的明细包括 [kv_fixed.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/kv_fixed.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [32768 个 token 的 KV Cache 有效数据量（分组方案采用 FP32 尺度）](results/Q05_01.csv)　derived/cache.csv · scripts/kv_eval.py
- [单独量化 K、V 及同时量化两者的对照结果](results/Q05_02.csv)　results/kv.jsonl
- [Lloyd-Max 码本正半轴重构值及正负对称区间的合计命中率](results/Q05_03.csv)　results/bins.jsonl · results/codebook.json
- [保持 V 不变时 K 的编码方式对 Attention 计算各环节的影响](results/Q05_04.csv)　results/kv.jsonl · results/bins.jsonl
- [归一化后的 K 经 4 位码本恢复后的范数分布](results/Q05_05.csv)　results/kv.jsonl · results/bins.jsonl
- [固定码本和范数修正后随机符号对 Attention 输出的影响](results/Q05_06.csv)　results/kv.jsonl
- [K 保留原精度时不同分组粒度对 V 和 Attention 输出的影响](results/Q05_07.csv)　results/kv.jsonl
- [每层每个 KV 头平均占用 400 字节时的位宽配置对照](results/Q05_08.csv)　results/kv.jsonl
