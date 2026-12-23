# S04　投影融合

先测不同输入行数下的投影，再用同一客户端核对服务收益。单行点积节省的时间不能直接折算成多路吞吐。

运行参数见每次启动的 runner.json。固定长度的性能数据和允许正常结束的任务评分分别统计。

## 实现与输入

[cworker.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/cworker.py) · [workbench.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/workbench.py) · [adaptive.py](../../03_%E6%A8%A1%E5%9E%8B%E9%87%8F%E5%8C%96%E4%B8%8E%E4%BD%8E%E7%B2%BE%E5%BA%A6%E6%8E%A8%E7%90%86/%E9%87%8F%E5%8C%96%E5%B7%A5%E5%85%B7/scripts/adaptive.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[s_ref](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_ref) · [s_pair2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/s_pair2) · [kw13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/kw13) · [km13](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/km13) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 5 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [两项输入投影合并前后的单次计算时间](results/S04_01.csv)　inventory/micro_proj
- [投影合并前后的服务吞吐与整批时间](results/S04_02.csv)　s_ref s_pair2 · regular
- [单行门控与上投影的增量显存、用时及误差](results/S04_03.csv)　inventory/micro_low
- [门控与上投影在不同输入行数下的计算时间](results/S04_04.csv)　inventory/micro_low
- [自适应投影与四位 KV Cache 的参数转换记录](results/S04_05.csv)　kw13 km13 · conversion.json
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
