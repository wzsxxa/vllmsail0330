# A09　跨应用连续编辑

区分连续填写、跨页修改与切换应用，比较逐次执行和合并动作。保留原始动作、回退和独立评分摘要。

按任务 ID、轮次和原件摘要配对。共同成功的全程加速按两边累计时长之比减 1 计算。全部尝试按各自成功次数除以全部用时计算。

## 实现与输入

[crossdesign.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/crossdesign.py) · [both_apps.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/both_apps.py) · [equal.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/equal.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visits) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/desktop) · [visionA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visionA) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/visits)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 8 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [逐次执行和合并执行在两类办公任务中的交付情况](results/A09_01.csv)　visits/proof{A,B,C} · transfer{A,B} · confirm.py · transfer.py · visionA
- [固定各轮共同成功的文件后两种计时范围内的速度变化](results/A09_02.csv)　visits/proof{A,B,C} · transfer{A,B} · confirm.py · transfer.py · visionA
- [演示文稿上共同成功文件的两轮实际输入和文件操作](results/A09_03.csv)　visits/proof{A,B,C} · transfer{A,B} · confirm.py · transfer.py · visionA
- [直接合并动作后保留、失去与新增的成功记录](results/A09_04.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [直接合并后各应用共同成功记录的累计用时与速度变化](results/A09_05.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [同一批四份原件在第一轮逐次执行与直接合并中的分歧](results/A09_06.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
