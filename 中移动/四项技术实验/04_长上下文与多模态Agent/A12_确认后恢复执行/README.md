# A12　确认后恢复执行

对同一任务比较确认后逐步执行与恢复连续执行。主模型两轮共同成功 63 次，含准备和评分的完成速度提升 137.27%，计入全部尝试后每小时成功数提升 63.42%。

按任务 ID、轮次和原件摘要配对。共同成功的全程加速按两边累计时长之比减 1 计算。全部尝试按各自成功次数除以全部用时计算。

## 实现与输入

[repair20.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/app/repair20.py) · [flexible.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/flexible.py) · [scopeedit.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/scopeedit.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[oneresumeA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/oneresumeA) · [oneresumeB](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/oneresumeB) · [onerenewA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/onerenewA) · [onerenewB](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/onerenewB) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visits) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/visits)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [相同原件和图宽下两次回退如何结束](results/A12_01.csv)　桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [发生回退、取得连续执行许可和实际执行多个动作的次数](results/A12_02.csv)　桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [固定原件后分两步检查动作限制和截图宽度对得分的影响](results/A12_03.csv)　桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [先只恢复连续执行，再只缩小画面时共同成功任务的变化](results/A12_04.csv)　桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [限定同一轮四种设置都通过的文件后逐步核对时间](results/A12_05.csv)　桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [每次都与同轮逐次执行配对时成功文件的保留情况](results/A12_06.csv)　桌面独立对照/raw/visits/{field,second,resume,renew}{A,B} · desktop/*.score.jsonl · *.check.json
- [两组试验各自共同交付的累计时间和完成速度](results/A12_07.csv)　桌面独立对照/raw/visits/{field,second,resume,renew}{A,B} · desktop/*.score.jsonl · *.check.json
- [正序与倒序各自的通过次数、共同文件和全程用时](results/A12_08.csv)　桌面独立对照/raw/visits/{field,second,resume,renew}{A,B} · desktop/*.score.jsonl · *.check.json
- [两项改动合用时各应用的成功数及共同通过记录的全程用时](results/A12_09.csv)　桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [同一批交付中模型与工具各自占用的时间](results/A12_10.csv)　桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [主模型回退规则改变后成功与失败的时间分配](results/A12_11.csv)　桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [保留所有失败尝试后的累计时间和每小时成功交付量](results/A12_12.csv)　桌面独立对照/raw/visits/{field,second,resume,renew}{A,B} · desktop/*.score.jsonl · *.check.json
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
