# Q09　任务质量与跨结构复核

以同一配置同时核对任务损失、检索和服务吞吐。分开保留单请求、并发、重复启动及不同模型结构的结果。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[pair.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/pair.py) · [evidence.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/evidence.py) · [retrieval.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/retrieval.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[both9](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/both9) · [ref9](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref9) · [repeat_both9](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/repeat_both9) · [repeat_fit2](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/repeat_fit2) · [repeat_w4kv2](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/repeat_w4kv2) · [db](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/db) · [d4](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/d4) · [d8](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/d8) · [n7](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/n7) · [ceval.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/both9/ceval.jsonl) · [gsm.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/both9/gsm.jsonl)

可重新计算的明细包括 [qualification.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/qualification.csv)、[score.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/score.csv)、[retrieval.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/retrieval.csv)、[single.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/single.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [不同表长及目标位置下的工单状态编号检索命中数](results/Q09_01.csv)　derived/retrieval.csv
- [联合量化前后 C-Eval 部分题目的选项变化](results/Q09_02.csv)　derived/score.csv · results/both9/ceval.jsonl
- [GSM8K 测试集上的答题变化和输出异常次数](results/Q09_03.csv)　derived/score.csv · results/both9/gsm.jsonl
- [相同题目在并发评测与单请求复测中的答对题数](results/Q09_04.csv)　derived/single.csv · derived/single_flip.csv
- [同一张卡上量化试验前后未量化模型的输出吞吐量（token/s）](results/Q09_05.csv)　derived/throughput.csv · derived/rounds.csv
- [全注意力模型的前馈投影占用、服务吞吐量与 C-Eval 答对题数](results/Q09_06.csv)　results/d4 · results/d8 · results/db
- [各量化配置在单路、四路和八路并发下的精度与吞吐联合判定](results/Q09_07.csv)　derived/qualification.csv
