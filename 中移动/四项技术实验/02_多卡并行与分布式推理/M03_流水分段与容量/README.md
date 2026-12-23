# M03　流水分段与容量

固定设备组移动分段边界，核对各段峰值、可用 KV Cache 和启动状态。保留容量不足的配置，分片推算与实机结果分开使用。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[largeplan.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/largeplan.py) · [ppworker.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/ppworker.py) · [pressure235.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/pressure235.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[pp24a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/pp24a) · [pp32a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/pp32a) · [pp34a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/pp34a) · [pp40a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/pp40a) · [plain14r](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/plain14r) · [lean14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/lean14) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory) · [lean6d](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/lean6d) · [lean8d](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/lean8d) · [load6lean](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/load6lean) · [load6orig](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/load6orig) · [main42](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/main42) · [main6d](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/main6d) · [main8d](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/main8d) · [main8e](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/main8e) · [mainEP](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/mainEP) · [mainTP](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/mainTP) · [meter6lean](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/meter6lean) · [meter6orig](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/meter6orig) · [q_b12](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/q_b12) · [q_pipe](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/q_pipe) · [seq6lean](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/seq6lean) · [seq6orig](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/seq6orig) · [t_b67v](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/t_b67v) · [t_pp67](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/t_pp67)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 6 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [双卡按层切分时前后两段的装载差异](results/M03_01.csv)　pp24a pp32a pp34a pp40a · runner.json · service.log · strong · group
- [双卡改变流水边界后不同并发量的生成速度](results/M03_02.csv)　pp24a pp32a pp34a pp40a · runner.json · service.log · strong · group
- [对同一组请求使用层内并行或两段流水的对照](results/M03_03.csv)　t_b67v t_pp67 q_b12 q_pipe · regular
- [四组公开检查点各层参数量与首尾附加权重](results/M03_04.csv)　inventory/ppplan.json · largeplan.py · 各模型所有分片头
- [八段配置中调整边界前后的各段层数](results/M03_05.csv)　inventory/ppplan.json · largeplan.py · 各模型所有分片头
- [等层分段和按字节调整边界时最重一段的容量](results/M03_06.csv)　inventory/ppplan.json · largeplan.py · 各模型所有分片头
- [前后两段各 32 层时去掉末段重复输入嵌入的结果](results/M03_07.csv)　plain14r lean14 · strong · service.log · pp_*.json
- [235B 检查点各进程装载占用及服务启动时间](results/M03_08.csv)　mainTP mainEP main42 main8e main8d main6d lean8d lean6d · service.log · runner.json · strong · ceval · env/suite235.sh · env/pipe235.sh · env/slim235.sh · inventory/share235.json
- [同一完整检查点下首先提交的请求与预热后的稳态表现](results/M03_09.csv)　mainTP mainEP main42 main8e main8d main6d lean8d lean6d · service.log · runner.json · strong · ceval · env/suite235.sh · env/pipe235.sh · env/slim235.sh · inventory/share235.json
- [六段流水处理长请求时的抢占次数和三批服务时间中位数](results/M03_10.csv)　load6orig load6lean · pressure.jsonl · service.log · src/pressure235.py · env/pressure235.sh
- [同一批长输入在两次运行中从开头连续一致的回答数](results/M03_11.csv)　seq6orig seq6lean · order235.jsonl · src/order235.py · env/repeat235.sh
- [相同长输入下完整答对的次数、逐行正确数和按单号核对的正确数](results/M03_12.csv)　meter6orig meter6lean · meter.jsonl · inventory/readingcards.json · src/meter235.py · env/meter235.sh
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
