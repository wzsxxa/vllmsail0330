# A06　工具状态与视觉输入复用

按工具返回版本核对历史状态。改变图片尺寸和图后文字，分别记录图像复用和实际命中的 token。

按请求、输入长度、并发和复用方式区分组别。服务时延和最终任务交付时间使用不同计时起止点。

## 实现与输入

[dialogs.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/dialogs.py) · [photobench.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/photobench.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[dia7](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/dia7) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/desktop) · [visionA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visionA) · [cold2](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/cold2) · [inventory](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/inventory) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/desktop)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 7 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [同一工单的四次返回在两种提交顺序下留下的值](results/A06_01.csv)　dia7/dialogs · inventory/state · dialogs.py · sid=0
- [模拟 1000 个会话的事件顺序和提交检查](results/A06_02.csv)　dia7/dialogs · inventory/state · dialogs.py
- [12 次实际工具查询在更正、重发和迟到之后的回答](results/A06_03.csv)　dia7/dialogs · inventory/state · dialogs.py
- [650 行历史记录中各次发给模型的实际输入和复用](results/A06_04.csv)　dia7/dialogs · inventory/state · dialogs.py
- [八张相同来源的桌面图按四种宽度重新编码与推理](results/A06_05.csv)　desktop/imgbench.jsonl · photobench.py · proofA_ref · visionA
- [保留或改变图文输入时两类缓存的实际命中](results/A06_06.csv)　desktop/imgbench.jsonl · photobench.py · proofA_ref · visionA
- [重新启动视觉服务后用相同的画面和问题重复五步访问](results/A06_07.csv)　desktop/imgbench · imgfresh · visionA · cold2 · photobench.py
- [只改图后文字时各分辨率下能复用的输入与响应时间](results/A06_08.csv)　desktop/imgbench.jsonl · photobench.py · proofA_ref · visionA
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
