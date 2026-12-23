# Q07　权重与KV Cache联合部署

保留后端缺失、页视图不匹配及修复记录。自适应 INT8 与四位 KV Cache 联用，输入输出各 128 token 时八路从 191.18 提高到 278.08 token/s。

核算时先按运行编号选择各自的 BF16 对照。score.csv 的 loss 是相对失分，point_delta 是正确率之差。吞吐按固定工作量正式轮次的中位数计算。

## 实现与输入

[worker.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/worker.py) · [kpatch.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/kpatch.py) · [kv_policy.py](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/kv_policy.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[ref9](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref9) · [both9](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/both9) · [ref2](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/ref2) · [fit2](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/fit2) · [w4kv2](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/w4kv2) · [skip](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/skip) · [route](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/route) · [padded](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/padded) · [padding.jsonl](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/results/padding.jsonl)

可重新计算的明细包括 [cache.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/cache.csv)、[qualification.csv](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/derived/qualification.csv)。

## 复核

复测所需的环境、输入与命令见 [操作说明](../%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [不同量化配置下的显存预算及引擎报告容量](results/Q07_01.csv)　derived/cache.csv · derived/inventory.csv
- [保留部分层的 BF16 KV Cache 后的有效数据量与平均 Attention 输出误差](results/Q07_02.csv)　results/skip · results/route · results/padded
- [混合精度部署中单层每个 8192 token 管理块的实际布局](results/Q07_03.csv)　results/padding.jsonl · results/padded
- [固定 INT4 权重时切换 KV Cache 格式前后的吞吐量（token/s）](results/Q07_04.csv)　derived/kv_fixed.csv
- [常规联合服务的量化参数及运行时检查](results/Q07_05.csv)　derived/inventory.csv
- [不同 KV Cache 读写方式下自适应 INT8 方案相对未量化模型的吞吐增幅](results/Q07_06.csv)　derived/profiles.csv
- [联合量化前后的单请求时延与整批输出吞吐量](results/Q07_07.csv)　derived/qualification.csv
