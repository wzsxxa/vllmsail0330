# Q10　INT4多路解码

固定 G32、输入通道缩放和三轮加权尺度重估，仅替换解码投影路径。八路 BF16 为 194.67 token/s，原 INT4 为 106.16，首版为 232.50，调优后为 251.88。

## 对照条件与结果

主模型沿用量化工具中的 BF16 检查点。单卡服务测量使用设备 14，端口 29814。四个进程各自启动，共用同一组请求。每档输入 128 token、固定生成 128 token，剔除 1 轮预热后取 5 轮吞吐中位数。TTFT 和 TPOT 取各请求中位数。设备 15 只用于算子核查。

|并发|BF16|原 INT4|首版融合|调优后|调优后相对 BF16|
|---:|---:|---:|---:|---:|---:|
|1|37.48|53.65|66.36|66.28|+76.85%|
|4|104.84|54.55|128.10|136.43|+30.13%|
|8|194.67|106.16|232.50|251.88|+29.39%|

原 INT4 在四路和八路的吞吐低于 BF16。新路径在装载时重排四位权重，解码时按组累加点积再乘 scale，减少整块恢复 BF16 权重产生的访存。单行、2 至 8 行、9 至 16 行分别派发，超过 16 行回退到反量化后调用线性层。行数指投影输入矩阵的行数，不能等同于服务并发。

八路 TPOT 从原 INT4 的 70.27 ms 降到 26.42 ms，BF16 为 36.42 ms。调优版八路 TTFT 为 706.94 ms，高于 BF16 的 633.26 ms。因此吞吐提升不能解释为首个 token 更快。

两版融合实现都在 C-Eval 上答对 1104/1346，BF16 为 1108/1346，相对损失 0.361%。本次原 INT4 仅测吞吐。没有配套的 GSM8K 或 16 路服务测量。其他批次的精度不填入本次空项。

## 实现、参数与原始记录

- [首版实现](first/run.py) 和 [调优版实现](final/run.py) 均保留可独立运行的源码。原 INT4 对应 fit4，融合实现对应 fast4。复测入口整合了原来分进程采集的步骤。
- [BF16](raw/ref/bf16)、[原 INT4](raw/old/fit4)、[首版](raw/new/fast4)、[调优版](raw/final/fast4) 分别保存 speed.jsonl，已评分的目录另有 ceval.jsonl。[原始汇总](raw/summary.json) 中 first 表示首版，fast4 表示调优版。
- [算子核查](raw/ppu15) 的 checked 和 finalcheck 各有 105 种形状。算子验证包括 16 行以上的回退路径。记录中的 relative_l2 是输出张量相对误差。
- [选参原始记录](tuning/cold) 每行依次是 N、K、M、并行参数 t、split 数、耗时（μs）。[测试程序](tuning/cold.py) 轮换 6 份权重，比较 240 组设置。选参数据不计入服务吞吐。[最终参数](final/int4_lab/fast.py) 按 N 和 K 查表。
- [通道统计](../量化工具/results/aware.jsonl)、[校准张量](../量化工具/results/calibration.safetensors) 和 [摘要](../量化工具/results/calibration.sha256) 与本次服务使用的三个输入逐字节一致。

## 可选实机复测

在当前目录执行。HYBRID 指向主模型，CE 指向 C-Eval 验证集 JSON。CARD 必须是已分配且空闲的设备，PORT 使用空闲端口，OUT 为尚未创建的目录。需配套的 PPU 运行时与 nvcc。首版复测切换到 first/run.py 并改用新的输出目录。

```bash
python final/run.py --model "$HYBRID" --card "$CARD" --port "$PORT" \
  --output "$OUT" --calibration "$PWD/../量化工具/results" \
  --variants fit4 fast4 --tests decode ceval --ceval "$CE"
python final/check_decode.py --card "$CARD"
```

以上服务命令会给 fit4 补跑评分。若只核算已有结果，从归档根目录运行 `python -B verify.py` 即可。


## 实现与输入

[fast.py](final/int4_lab/fast.py) · [decode.cu](final/int4_lab/decode.cu) · [run.py](final/run.py) · [check_decode.py](final/check_decode.py)

主要记录见下列路径。编号与服务启动时使用的名称一致。

[ref](raw/ref) · [old](raw/old) · [new](raw/new) · [final](raw/final) · [ppu15](raw/ppu15) · [tuning](tuning)

## 复核

本目录的实机命令见上文。 从归档根目录运行 `python -B verify.py` 可核对完整性并复算主要指标。下列 CSV 保留对照明细及其显示精度，未舍入值以原始记录和复算文件为准。

- [固定长度的吞吐与时延](results/Q10_01.csv)　raw/summary.json · speed.jsonl
- [逐题核分](results/Q10_02.csv)　raw/summary.json · ceval.jsonl
