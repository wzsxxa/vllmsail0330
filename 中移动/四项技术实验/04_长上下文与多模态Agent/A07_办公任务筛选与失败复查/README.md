# A07　办公任务筛选与失败复查

按原件摘要、任务 ID 和评分函数核对筛选与失败原因。结果范围为选取的办公任务，不能推断完整 OSWorld 成绩。

按任务 ID、轮次和原件摘要配对。共同成功的全程加速按两边累计时长之比减 1 计算。全部尝试按各自成功次数除以全部用时计算。

## 实现与输入

[selection.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/selection.py) · [agent.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/agent.py) · [judge.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/judge.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visits) · [visionA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visionA) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/visits)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 8 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [所选 OSWorld 版本中三个应用的任务筛选和原文件检查](results/A07_01.csv)　desktop/selection.json · transfer.json · untouched.score · unopened.score · selection.py · imore.py
- [三类桌面文件的工具执行方式与完成依据](results/A07_02.csv)　app/agent.py · actions.py · visual.py · slides_agent.py · judge.py · ijudge.py
- [改变图像宽度及每轮动作上限后的四组完整尝试](results/A07_03.csv)　visits/world0_* · app/design.py · agent.py · judge.py
- [首次放宽动作数后无法执行的回复及实际占用](results/A07_04.csv)　visits/world0_* · app/design.py · agent.py · judge.py
- [分步调整动作输出和可见状态时的全题结果](results/A07_05.csv)　visits/structA_* · pairA_* · pairB_* · viewA_* · structured.py · fast.py · visual.py
- [采用 768 像素画面时同题配对的得失](results/A07_06.csv)　visits/structA_* · pairA_* · pairB_* · viewA_* · structured.py · fast.py · visual.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
