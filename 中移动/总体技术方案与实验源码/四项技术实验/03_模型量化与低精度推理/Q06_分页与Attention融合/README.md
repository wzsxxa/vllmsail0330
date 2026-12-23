# Q06　分页与Attention融合

核对码字、实际页跨度和读写地址，再比较不同上下文长度的融合耗时。分页隔离和数值误差分别核验。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[paged.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/paged.py) · [fastkv.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/fastkv.py) · [writekv.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/writekv.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[trace262.json](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/trace262.json) · [paged.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/paged.jsonl) · [padding.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/padding.jsonl) · [fastverify.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/fastverify.jsonl) · [writecheck.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/writecheck.jsonl) · [rotcheck.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/rotcheck.jsonl) · [rotcost.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/rotcost.jsonl) · [fastgrid.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/fastgrid.jsonl)

可重新计算的明细包括 [operators.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/operators.csv)、[timings.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/timings.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [每个 token 在单个 KV 头内的 262 字节布局](results/Q06_01.csv)　results/trace262.json · scripts/trace_record.py
- [关闭量化后不同旋转设置下的 K 恢复误差和 Attention 输出误差](results/Q06_02.csv)　results/rotcheck.jsonl
- [三种 Hadamard 旋转实现在不同输入规模下的设备用时（μs）](results/Q06_03.csv)　results/rotcost.jsonl
- [第 47 层融合 Attention 在不同历史长度下相对各参照的误差](results/Q06_04.csv)　results/fastverify.jsonl · results/paged.jsonl
- [固定为 64 段后两种实现完成单请求 Attention 的设备用时](results/Q06_05.csv)　results/fastgrid.jsonl · results/paged.jsonl
