# A04　检索与会话版本

分别用长表和中英文段落定位问题核查答案。缩短输入时同时检查漏读和读取过期内容的风险。

按请求、输入长度、并发和复用方式区分组别。服务时延和最终任务交付时间使用不同计时起止点。

## 实现与输入

[sessions.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/sessions.py) · [far.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/far.py) · [versions.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/versions.py) · [chinese.py](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/src/chinese.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[lb14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/lb14) · [lk14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/lk14) · [clip15](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/clip15) · [read14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/read14) · [readk14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/readk14) · [choice4](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/choice4) · [choice5](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/choice5) · [kc14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/kc14) · [long14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/long14) · [noc14](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/raw/noc14)

## 复核

复测所需的环境、输入与命令见 [操作说明](../../%E5%85%AC%E5%85%B1%E7%8E%AF%E5%A2%83/%E6%8E%A8%E7%90%86/README.md)第 7 节。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [查询、修改和恢复版本时三种服务在相同问题上的累计用时](results/A04_01.csv)　noc14 long14 kc14 · search · sessions.py
- [放宽至 131072 个 token 后同一批工单问题的处理结果](results/A04_02.csv)　lb14 lk14 · far · far.py · sessions.bill
- [同一份 7300 行资料在五个连续问题中的前缀响应](results/A04_03.csv)　lb14 lk14 · far · far.py · sessions.bill
- [同一工单修改和恢复时两种查找方式返回的实际处理码](results/A04_04.csv)　clip15 · windows998 · windows4942 · versions.py · lb14/far · 998 · 0
- [两组独立工单记录在三种资料组织方式下的结果](results/A04_05.csv)　clip15 · windows998 · windows4942 · versions.py · lb14/far
- [LongBench 两个中文任务在不同输入组织与 KV Cache 下的实测](results/A04_06.csv)　read14 readk14 · cn_lookup_all · cn_lookup_three · cn_qa_all · chinese.py
- [中文段落定位只取前三个候选时漏掉的原段落](results/A04_07.csv)　read14 readk14 · cn_lookup_all · cn_lookup_three · cn_qa_all · chinese.py
- [中文三段输入漏掉的四道题在选择资料时的实测分数](results/A04_08.csv)　choice4/language_zh · choice5/language_en · route_read.py
- [在中英文段落定位中根据匹配情况决定是否保留原文](results/A04_09.csv)　choice4/language_zh · choice5/language_en · route_read.py
- [按资料是否缩减分组核对真实段落和回答](results/A04_10.csv)　choice4/language_zh · choice5/language_en · route_read.py
- [分组序列与测量点](results/%E5%BA%8F%E5%88%97.json)（含各组来源）
