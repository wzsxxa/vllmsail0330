# S09　单卡端到端对照

比较原版、仅融合、仅预测和两者联合。首轮输入输出各 128 token 时单路从 37.74 升至 59.73 token/s。三轮共 18 组，逐批有 89/90 达到 20% 增幅。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[paired.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/tools/paired.py) · [measure.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/measure.py) · [quality.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/quality.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[s_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_ref) · [s_join2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_join2) · [s_pair2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_pair2) · [s_f2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_f2) · [sr2b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/sr2b) · [sj2b](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/sj2b) · [soak6](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/soak6) · [aged13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/aged13) · [d0q](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d0q) · [d1q](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d1q) · [d3q](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/d3q) · [dblq](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/dblq) · [e215](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/e215) · [e315](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/e315) · [eb15](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/eb15) · [front6](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/front6) · [frontj6](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/frontj6) · [h1b0m0](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b0m0) · [h1b0m2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b0m2) · [h1b0m3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b0m3) · [h1b1m0](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b1m0) · [h1b1m2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b1m2) · [h1b1m3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b1m3) · [h1b2m0](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b2m0) · [h1b2m2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b2m2) · [h1b2m3](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/h1b2m3) · [hb1q](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/hb1q) · [x1lr](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/x1lr) · [x1lv](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/x1lv) · [x1sr](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/x1sr) · [x1sv](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/x1sv)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 4 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [单卡相同权重条件下投影合并与两步预测的分项结果](results/S09_01.csv)　s_ref s_pair2 s_f2 s_join2 · regular
- [固定输出总量下各组请求的累计用时](results/S09_02.csv)　s_ref s_join2 · regular · 各组 5 批相加
- [单卡服务的首个 token、后续 token 与整批完成时间](results/S09_03.csv)　s_ref s_join2 · regular · 客户端记录
- [单卡更换巡检记录与启动顺序后的增幅复验](results/S09_04.csv)　s_ref s_join2 · regular · sr2b sj2b · rep_b · rep_c
- [改为按块读取响应后单卡六种负载的独立复测](results/S09_05.csv)　front6 frontj6 · regular rep_b rep_c · buffer.py · measure.py
- [固定输入后改变回答长度的单卡独立对照](results/S09_06.csv)　eb15 e215 e315 · edge.jsonl · sr2b / rep_b · src/edges.py
- [单卡轮换启动顺序后各组吞吐增幅及达标批数](results/S09_07.csv)　h1b0m0 h1b0m2 h1b0m3 h1b1m0 h1b1m2 h1b1m3 h1b2m0 h1b2m2 h1b2m3 · hold · src/hold.py · env/hold.sh
- [单卡各类负载采用两步与三步预测时的响应间隔](results/S09_08.csv)　h1b0m2 h1b1m2 h1b2m2 h1b0m3 h1b1m3 h1b2m3 · hold · rows.t · service.log · src/buffer.py
- [单卡综合配置与原版服务逐题对照](results/S09_09.csv)　s_ref s_join2 · ceval · gsm
- [在相同卡组上重新部署原版与三步预测后的逐题核对](results/S09_10.csv)　hb1q h1b2m3 · ceval · gsm · src/quality.py
- [全 Attention 对照模型反向启动试验中的性能与任务检查](results/S09_11.csv)　d0q d1q d3q dblq · regular · ceval · gsm
- [单卡更换主干及请求内容后的相同工作量对照](results/S09_12.csv)　x1lr x1lv x1sr x1sv · newticket · mathprefix · ceval · gsm · transfertext.py · checktext.sh
- [单卡连续混合请求各组的吞吐与尾部延迟](results/S09_13.csv)　soak6 · soak
- [保持输入不变连续运行 320 轮后的吞吐与输出一致性](results/S09_14.csv)　aged13 · sentinel · aging.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
