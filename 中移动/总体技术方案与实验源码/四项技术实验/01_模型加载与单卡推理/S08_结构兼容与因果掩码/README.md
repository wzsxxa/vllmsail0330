# S08　结构兼容与因果掩码

对照不同主干的启动、逐题输出与多位置验证。先确认各位置能读的历史范围，再判断输出速度。筛查子集单列。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[causal.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/causal.py) · [quality.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/quality.py) · [residue.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/residue.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[gg9](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/gg9) · [ds15](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/ds15) · [kk2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/kk2) · [denseFull](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/denseFull) · [sparseFull](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/sparseFull) · [textFull](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/textFull) · [km13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/km13) · [fmtDense](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/fmtDense) · [fmtSparse](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/fmtSparse) · [fmtText](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/fmtText) · [g13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/g13) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory) · [kmtp9](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/kmtp9) · [kw10](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/kw10) · [kw13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/kw13) · [live11](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/live11) · [live13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/live13) · [qlens4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/qlens4) · [qlense4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/qlense4) · [s_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_ref) · [wmtp8](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/wmtp8)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 5 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [四种结构完成文本推理服务的装载记录](results/S08_01.csv)　inventory/{hybrid, gl9, ds16, k16} · s_ref gg9 ds15 kk2 / service.log
- [相同长度下四类模型的文本请求及小样本检查](results/S08_02.csv)　s_ref regular · gg9 ds15 kk2 test · CE 前 128 · GSM 前 64
- [四种文本服务在两套完整题集上的判定与回答长度限制](results/S08_03.csv)　s_ref denseFull sparseFull textFull · ceval gsm · env/archfull.sh · src/quality.py
- [按原提示重新答题后检查末行格式与数值提取](results/S08_04.csv)　denseFull sparseFull textFull fmtDense fmtSparse fmtText · gsm · src/residue.py · env/tailstudy.sh
- [按投影、KV Cache 与预测方式拆分的故障对照](results/S08_05.csv)　kw10 kmtp9 wmtp8 km13 live11 · regular · gsm_screen · km13 gsm[:64]
- [两种执行方式在第一处四位 Attention 的验证记录](results/S08_06.csv)　qlens4 qlense4 · requests · lens · 最后 4 个独立请求
- [静态图回放中各类验证行的映射核验](results/S08_07.csv)　inventory/causal
- [低比特与两步预测组合修复前后的完整题集结果](results/S08_08.csv)　s_ref wmtp8 kw10 km13 live11 live13 · ceval · gsm
- [同一卡上低比特单步与逐行验证的有效服务吞吐](results/S08_09.csv)　g13 kw13 live13 · regular
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
