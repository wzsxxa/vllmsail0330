# M07　专家放置

根据路由计数重排专家，复核置换、通信和任务得分。负载均衡不保证所有输入形状下都能提速。

先对齐物理卡、拓扑和请求。独立多卡对照的正式吞吐按整组总输出与总耗时计算。早期试跑、通信微测和副本拆组各用自己的参照。

## 实现与输入

[expertmap.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/expertmap.py) · [selector.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/selector.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[mapping](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/mapping) · [dex7](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/dex7) · [dst45](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/dst45) · [dse45](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/dse45) · [epg45](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/epg45) · [ept23a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/ept23a) · [ept23b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/ept23b) · [ept23c](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/ept23c) · [ex2a](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/ex2a) · [ex2b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/ex2b) · [mainEP](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/mainEP) · [mainTP](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/mainTP)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 6 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [留出请求在代表性稀疏层中的专家选择次数](results/M07_01.csv)　dex7/routing.jsonl · mapping/balance.jsonl · expertmap.py
- [不同专家分组数量下的平均偏差与较重层的偏差](results/M07_02.csv)　dex7/routing.jsonl · mapping/balance.jsonl · expertmap.py
- [两组专家在不同类型的留出请求上的平均负载偏差](results/M07_03.csv)　dex7/routing.jsonl · mapping/balance.jsonl · expertmap.py
- [同时检查两个阶段后保留的重排层及留出请求的负载偏差](results/M07_04.csv)　mapping/select.jsonl · selector.py
- [双卡重排时八个原始专家编号对应的新编号](results/M07_05.csv)　mapping/permutation2.json · mapping/verified.json
- [两张相同物理卡上三个稀疏模型部署方式的输出吞吐](results/M07_06.csv)　dst45 dse45 epg45 · regular
- [稀疏模型小样本答题及两种 EP 布局的逐题差异](results/M07_07.csv)　dst45 dse45 epg45 · ceval · gsm
- [重排前后按原编号比较同一输入位置选中的六个专家](results/M07_08.csv)　dex7 ex2a ex2b · mapping/permutation2.json · mapping/exchange.jsonl · exchange.py
- [第二组双卡使用三种专家顺序时的输出吞吐与完整题集得分](results/M07_09.csv)　ept23a ept23b ept23c · regular · group · ceval · gsm · mapping/selectedok.json
- [结合原始专家顺序检查重排后逐题判分的变化](results/M07_10.csv)　ept23a ept23b ept23c · regular · group · ceval · gsm · mapping/selectedok.json
- [切换专家放置方式后同一组八卡的吞吐及首个 token 到达时间](results/M07_11.csv)　mainTP mainEP · regular · env/suite235.sh
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
