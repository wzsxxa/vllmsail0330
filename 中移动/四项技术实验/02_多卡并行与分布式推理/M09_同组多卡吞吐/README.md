# M09　同组多卡吞吐

固定物理卡和请求，按实际返回 token 总量除以总时间。四卡首轮提升 20.43%，八卡跨组提升 34.97%，八卡 ICN 连通时下降 6.48%。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[parallel13.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/src/parallel13.py) · [paired13.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/tools/paired13.py) · [end13.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/tools/end13.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[ms4a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4a) · [ms4k](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4k) · [ms4b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4b) · [ms4c](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4c) · [ms8a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8a) · [ms8k](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8k) · [ms8b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8b) · [ms8kb](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8kb) · [ms8c](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8c) · [ms8kc](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8kc) · [load6lean](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/load6lean) · [load6orig](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/load6orig) · [md2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/md2) · [md4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/md4) · [md8](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/md8) · [micro13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/micro13) · [mp2a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mp2a) · [mp44a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mp44a) · [mp4a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mp4a) · [mp8a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mp8a) · [mp8k](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mp8k) · [mp8r](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/mp8r) · [ms22a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms22a) · [ms44a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms44a) · [ms44c](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms44c) · [ms4f](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4f) · [ms4u](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms4u) · [ms8d](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/ms8d) · [vx44](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/vx44) · [vx8](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/vx8) · [vx8k](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/vx8k)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E5%A4%9A%E5%8D%A1%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [同组对照中保留的条件和实际改变的部分](results/M09_01.csv)　多卡独立对照/raw/ms4a、ms4k、ms4u、ms4f、ms8a、ms8d、ms8k · grid · parallel13.py · native13.py · load6orig、load6lean
- [TP8 在相同卡组上两次调整归约实现后的端到端吞吐](results/M09_02.csv)　多卡独立对照/raw/ms4a、ms4k、ms4u、ms4f、ms8a、ms8d、ms8k · grid · parallel13.py
- [八卡调整归约前后的请求首响、输出间隔和完成时延](results/M09_03.csv)　多卡独立对照/raw/ms4a、ms4k、ms4u、ms4f、ms8a、ms8d、ms8k · grid · parallel13.py
- [每批最后关闭的响应流在首个 token 前后各用多少时间](results/M09_04.csv)　多卡独立对照/raw/ms8a、ms8k · grid.jsonl · end13.py
- [TP4 在相同卡组上分片归约和两次选参后的整批吞吐](results/M09_05.csv)　多卡独立对照/raw/ms4a、ms4k、ms4u、ms4f、ms8a、ms8d、ms8k · grid · parallel13.py
- [更换输入后四卡和八卡归约的逐组吞吐增幅](results/M09_06.csv)　多卡独立对照/raw/ms4f、ms4b、ms4c、ms8b、ms8kb、ms8c、ms8kc · check、hold
- [首轮和复测中每次固定归约配置的全部工作量](results/M09_07.csv)　多卡独立对照/raw/ms4a、ms4k、ms4u、ms4f、ms8a、ms8d、ms8k · grid · parallel13.py · ms4b、ms4c、ms8b、ms8kb、ms8c、ms8kc · check
- [保持九种负载的比例不变时三次对照的整体吞吐](results/M09_08.csv)　多卡独立对照/raw/grid、check、hold · check13.py · same_mix
- [同时在途请求数固定且完成一条即补入一条时的八卡吞吐](results/M09_09.csv)　多卡独立对照/raw/ms8b、ms8kb、ms8c、ms8kc · rolling.jsonl · continuous13.py
- [使用相同的归约程序时，两组设备内每次通信各节省多少时间](results/M09_10.csv)　多卡独立对照/raw/micro13 · out8、in8、more256_8、linkfast8 · paired13.micro
- [同一套归约实现移入八卡连通组后的同卡对照](results/M09_11.csv)　多卡独立对照/raw/mp8r、mp8k、ms8a、ms8k · grid.jsonl · 多卡独立对照/env/carry.sh
- [两组八卡内分别比较单个 TP8 和两个 TP4 的整机吞吐](results/M09_12.csv)　多卡独立对照/raw/ms8a、ms44a、mp8a、mp44a · grid · topology13.py
- [同一组八张卡拆成两个 TP4 后三次对照的增幅](results/M09_13.csv)　多卡独立对照/raw/ms8a/b/c、ms44a/b/c · grid、check
- [根据首轮输入总量选定常驻布局后在 B、C 两轮复测的结果](results/M09_14.csv)　多卡独立对照/raw/fixed_layout.json · check · site13.py
- [固定 32 路时四种输入和三种输出逐一配对的吞吐](results/M09_15.csv)　多卡独立对照/raw/sweep_plan.json · ms8kc、ms8c、ms44c · boundary.jsonl · sweep13.py
- [固定两套选择条件后，用新工单比较常驻布局](results/M09_16.csv)　多卡独立对照/raw/length_plan.json · vx8、vx8k、vx44 · validation.jsonl · holdout13.py
- [八卡单组、内置数据并行和双入口轮流分配的吞吐](results/M09_17.csv)　多卡独立对照/raw/ms8a、md8、ms44a · grid
- [同为 32 路时已有用户收完回答却仍有人未收到首个 token 的批次](results/M09_18.csv)　多卡独立对照/raw/md8、ms44a · grid · delay13.py
- [按同一卡组各自的全部测试任务核算拆分前后吞吐](results/M09_19.csv)　多卡独立对照/raw/mp2a、md2、mp4a、md4、ms4a、ms22a、mp8a、mp44a、ms8a、ms44a、md8
- [按相同输入成对抽取批次后整体增幅的波动范围](results/M09_20.csv)　多卡独立对照/raw/grid、check · check13.py · 各服务记录
- [在完整题集上逐题核对不同归约实现与副本布局的得分变化](results/M09_21.csv)　多卡独立对照/raw/ms4b ms4k · ms4b ms4u · ms4b ms4f · ms8a ms8d · ms8a ms8k · ms8b ms8kb · ms8a ms44a · mp8a mp44a · ceval、gsm
- [相同 GSM8K 问题的输出总量和判分内容](results/M09_22.csv)　多卡独立对照/raw/ms4b ms4k · ms4b ms4u · ms4b ms4f · ms8a ms8d · ms8a ms8k · ms8b ms8kb · ms8a ms44a · mp8a mp44a · ceval、gsm
- [保持配置重新启动与改变八卡归约时的逐题判定变化](results/M09_23.csv)　多卡独立对照/raw/ms8a、ms8k、ms8b、ms8kb · variety13.py
- [两轮八卡对照中至少一轮得分变化的全部 GSM8K 题目](results/M09_24.csv)　多卡独立对照/raw/ms8a、ms8k、ms8b、ms8kb · gsm.jsonl · variety13.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
