# A13　独立复测与失败成本

独立复测中共同成功 62 次，全程完成速度提升 130.47%，按全部尝试核算提升 68.25%。另列限制恢复次数的对照和逐题剔除结果。

按任务 ID、轮次和原件摘要配对。共同成功的全程加速按两边累计时长之比减 1 计算。全部尝试按各自成功次数除以全部用时计算。

## 实现与输入

[confirm20.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/app/confirm20.py) · [guarded20.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/app/guarded20.py) · [omit.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/tools/omit.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[oneverifyA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/oneverifyA) · [oneverifyB](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/oneverifyB) · [oneguardA](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/oneguardA) · [oneguardB](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/oneguardB) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/visits) · [desktop](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/desktop) · [visits](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/raw/visits)

[逐题剔除统计](逐题剔除.csv) 按任务编号跨轮次移除同一道题。

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/%E6%A1%8C%E9%9D%A2%E7%8B%AC%E7%AB%8B%E5%AF%B9%E7%85%A7/README.md)。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [只保留逐次执行和两项改动的两轮独立复测](results/A13_01.csv)　桌面独立对照/raw/visits/verify{A,B}_{raw,focus} · confirm20.py · repair20.py
- [同一份演示文稿的动作终态、文件检查与任务判定](results/A13_02.csv)　桌面独立对照/raw/visits/verify{A,B}_{raw,focus} · confirm20.py · repair20.py · 桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [两次试验四轮均由两种流程完成的同一批文件](results/A13_03.csv)　桌面独立对照/raw/visits/verify{A,B}_{raw,focus} · confirm20.py · repair20.py · 桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [按同一份文件上两种方式的实际开工顺序拆分记录](results/A13_04.csv)　桌面独立对照/raw/visits/verify{A,B}_{raw,focus} · confirm20.py · repair20.py · 桌面独立对照/raw/visits/{resume,renew}{A,B}_{raw,ui,joint,focus} · desktop/*.rules.jsonl
- [复制页面与单词着色在两种恢复规则下的执行记录](results/A13_05.csv)　桌面独立对照/raw/visits/guard{A,B}_{raw,focus,safe} · guarded20.py · guardplan20.py
- [切回原图后获得连续执行机会的次数及无效回复](results/A13_06.csv)　桌面独立对照/raw/visits/guard{A,B}_{raw,focus,safe} · guarded20.py · guardplan20.py
- [限制回退后恢复次数时逐对核对得分](results/A13_07.csv)　桌面独立对照/raw/visits/guard{A,B}_{raw,focus,safe} · guarded20.py · guardplan20.py
- [同一批任务得分逐项相同时按成败状态分解累计时间](results/A13_08.csv)　桌面独立对照/raw/visits/guard{A,B}_{raw,focus,safe} · guarded20.py · guardplan20.py
- [同轮同服务只改变恢复条件时的交付用时和与逐次执行的差距](results/A13_09.csv)　桌面独立对照/raw/visits/guard{A,B}_{raw,focus,safe} · guarded20.py · guardplan20.py
- [仅取三种处理方式都完成的记录后重新比较](results/A13_10.csv)　桌面独立对照/raw/visits/guard{A,B}_{raw,focus,safe} · guarded20.py · guardplan20.py
- [分轮对照逐次执行时两种恢复规则的表现](results/A13_11.csv)　桌面独立对照/raw/visits/guard{A,B}_{raw,focus,safe} · guarded20.py · guardplan20.py
- [保留所有失败记录后各自每小时交付量的变化](results/A13_12.csv)　桌面独立对照/raw/visits/guard{A,B}_{raw,focus,safe} · guarded20.py · guardplan20.py
- [相同执行记录按任务、文件和主动保存三种条件重新配对](results/A13_13.csv)　桌面独立对照/raw/visits/{field,second,resume,renew,verify,guard}{A,B} · desktop/*.score.jsonl · *.check.json
- [两轮均能交付的固定原件再次比较](results/A13_14.csv)　桌面独立对照/raw/visits/{field,second,resume,renew,verify,guard}{A,B} · desktop/*.score.jsonl · *.check.json
- [依次去掉一个共同成功任务编号的全部轮次后重新计时](results/A13_15.csv)　桌面独立对照/raw/visits/{field,second,resume,renew,verify,guard}{A,B} · desktop/*.score.jsonl · *.check.json
- [按任务编号重复抽样所得的速度、得分及交付量区间](results/A13_16.csv)　桌面独立对照/raw/visits/{field,second,resume,renew,verify,guard}{A,B} · desktop/*.score.jsonl · *.check.json
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
