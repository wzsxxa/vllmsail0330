# A11　缩图与连续执行消融

用相同截图单独计量缩图，再对照任务全程。将图片大小和动作合并分别改变，保留较小模型的独立结果。

按任务 ID、轮次和原件摘要配对。共同成功的全程加速按两边累计时长之比减 1 计算。全部尝试按各自成功次数除以全部用时计算。

## 实现与输入

[frame20.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/tools/frame20.py) · [field20.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/app/field20.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[frameA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/frameA) · [frameB](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/frameB) · [frameSmallA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/frameSmallA) · [frameSmallB](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/frameSmallB) · [onefieldA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/onefieldA) · [onesecondA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/onesecondA) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visits) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/visits)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [同一批首屏以三种宽度送入服务并固定输出 16 个 token](results/A11_01.csv)　桌面独立对照/raw/frame{,Small}{A,B}/frames.jsonl · tools/frame20.py · secondA_raw/step0
- [在同一张首屏上计算缩图前后首段响应时间之差](results/A11_02.csv)　桌面独立对照/raw/frame{,Small}{A,B}/frames.jsonl · tools/frame20.py · secondA_raw/step0
- [同一服务内交叉试验的文件次数和请求计数](results/A11_03.csv)　桌面独立对照/raw/visits/{field,second,resume,renew}{A,B} · desktop/*.score.jsonl · *.check.json · *.observed.json
- [只将常规画面从 960 缩到 640 像素时逐题得分的变化](results/A11_04.csv)　桌面独立对照/raw/visits/{field,second}{A,B}_{raw,ui,joint} · desktop/*.plan.json
- [两种图宽下共同成功任务所用的请求、输入和输出](results/A11_05.csv)　桌面独立对照/raw/visits/{field,second}{A,B}_{raw,ui,joint} · desktop/*.plan.json
- [只改变图宽后共同成功任务用时及全部尝试的交付速度](results/A11_06.csv)　桌面独立对照/raw/visits/{field,second}{A,B}_{raw,ui,joint} · desktop/*.plan.json
- [缩图时两份演示文稿和一份表格的请求次数与文件得分](results/A11_07.csv)　桌面独立对照/raw/visits/{field,second}{A,B}_{raw,ui,joint} · desktop/*.plan.json · *.effects.jsonl
- [全部尝试中未交付文件的时间及包含截断回复的部分](results/A11_08.csv)　桌面独立对照/raw/visits/{field,second}{A,B}_{raw,ui,joint} · desktop/*.plan.json
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
