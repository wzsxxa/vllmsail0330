# A08　相同文件重复交付

同一任务按轮次配对，比较两边都成功的文件。另列所有尝试，避免漏掉失败动作消耗的时间。

按任务 ID、轮次和原件摘要配对。共同成功的全程加速按两边累计时长之比减 1 计算。全部尝试按各自成功次数除以全部用时计算。

## 实现与输入

[confirm.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/confirm.py) · [range_checks.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/range_checks.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visits) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/desktop) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/visits)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 8 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [交换先后及更换任务顺序后三轮逐题判定](results/A08_01.csv)　visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py
- [四项工作表修改出现相反判定时的动作与结果](results/A08_02.csv)　visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py · A · desktop/range_checks.json
- [按轮次、应用及每轮都交付的文件分别计算用时](results/A08_03.csv)　visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py
- [在共同成功与其他任务上实际消耗的推理和操作次数](results/A08_04.csv)　visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py
- [把同一项工作的时间分解到模型请求、画面准备和文档编辑](results/A08_05.csv)　visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py
- [三轮中每种终止状态的总数、通过数和用时](results/A08_06.csv)　visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py
- [从开始执行到完成评分逐步扩大计时范围的影响](results/A08_07.csv)　visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py
- [按原始任务整体抽样得到的三个指标的区间端点](results/A08_08.csv)　visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py · trial20.samples · 50000 · seed=810
- [统一每次输出预算和隔离方式后的五组完整重跑](results/A08_09.csv)　visits/equal_{ref,one,six,big,free} · desktop/equal.json · equaldsg.py · equal.py
- [改变一组条件后两种设置均能完成的实际文件数和用时](results/A08_10.csv)　visits/equal_{ref,one,six,big,free} · desktop/equal.json · equaldsg.py · equal.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
