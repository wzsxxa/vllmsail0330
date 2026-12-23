# A10　交付前检查

比较无检查、限定对象和结果检查三种策略，观察额外确认请求能否抵消返工成本。以最终文件得分判断交付。

按任务 ID、轮次和原件摘要配对。共同成功的全程加速按两边累计时长之比减 1 计算。全部尝试按各自成功次数除以全部用时计算。

## 实现与输入

[watchdesign.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/watchdesign.py) · [assurance.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/assurance.py) · [target_audit.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/app/target_audit.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visits) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/desktop) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/visits)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 8 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [查找公式与三个段落在保存后实际留下的内容](results/A10_01.csv)　visits/watch{A,B}_{plain,scoped,check} · watchdesign.py · assurance.py · target_audit.py · desktop/target{A,B}.json · desktop/range_checks
- [增加选区反馈和结果校验后两轮任务的执行情况](results/A10_02.csv)　visits/watch{A,B}_{plain,scoped,check} · watchdesign.py · assurance.py · target_audit.py · desktop/target{A,B}.json
- [加入回退和填充检查后逐次执行与逐页确认的得分](results/A10_03.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [加入回退和填充检查后共同成功文件的累计用时](results/A10_04.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [第一轮三种处理方法在相同原件上的调用和得分](results/A10_05.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [按对象确认时工具实际完成的定位、拦截和回退](results/A10_06.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [按对象确认与逐次执行的得分及共同成功次数](results/A10_07.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [按对象确认后共同文件的执行和全程用时](results/A10_08.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [64 对共同成功记录在各环节的累计用时](results/A10_09.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [三次试验保留全部成功和失败记录后的交付量](results/A10_10.csv)　visits/{cross,flex,scope}{A,B}_{raw,ui} · desktop/scope{A,B}_ui.rules · desktop/restart.json · 桌面独立对照/raw/desktop/cases20.json
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
