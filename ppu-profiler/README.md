# 单请求 Prefill 与 Decode 窗口采集

在 PPU 版 vLLM 0.33 中用 `--worker-cls window_worker.WindowWorker` 加载 [Worker 子类](window_worker.py)。原厂包无需修改。仅用于单卡、单请求、普通自回归采样。请使用专用服务，采集计划会被下一个新请求消费。

## 复现

两个终端都进入仓库的 `ppu-profiler`，使用同一厂商 Python 环境。终端一启动服务，按实际空闲卡和权重路径调整参数。

```bash
CUDA_VISIBLE_DEVICES=2 MODEL=/path/to/Qwen3.8-27B bash serve.sh
```

服务监听 127.0.0.1，默认端口 18527。如需改端口，在两个终端设置相同的 PORT。等待 /health 返回 200 后在终端二运行：

```bash
python benchmark.py
python summarize.py
```

原始采集文件在本目录的 `.local/`，不提交。汇总脚本校验 CPU 标记、检查设备 Kernel、移除主机名和原始路径后导出到 `results/`。重跑前请在没有请求时将旧的 `.local/` 移到备份目录并重新创建空目录。完成后在服务终端按 Ctrl+C 停止。

## 计数和计时

- 输入固定为 24 个 Token ID（1000 至 1023），关闭前缀缓存，贪心采样并忽略 EOS。先预热 32 个输出 Token，再串行运行三次无采集基线和两次有采集请求，每次生成 256 个 Token。
- 第 0 步为完整 Prefill，产生第 1 个输出 Token。第 i 次 Decode 产生第 i+1 个输出 Token。Worker 按请求 ID、调度数量和已计算 Token 数校验步号。分块 Prefill、混批和投机解码不在本例范围内。
- 每个采集请求分别记录 Prefill 和连续 4 次 Decode。early 采第 1–4 步，middle 采第 128–131 步。只在窗口边界同步设备。窗口内的 forward 包含 Worker 执行逻辑，sample 覆盖采样调用。CPU 标记时长不能当作设备耗时。
- 第三次采集 primed 提前从第 121 步开始，保留 121–131 全窗口，便于对照后四步。首个 Prefill 窗口已经调用过 Profiler，但再次启动仍会引入开销。窗口末尾的同步和导出会阻塞 Worker，采集请求的客户端耗时包含这种扰动。
- 客户端使用本地 SSE 流，要求每个含 Token 的事件恰好有一个 ID。TPOT 为最后和首个 Token 到达时差除以 255。未采集基线用来估计速度，Trace 用于观察算子和空隙。

## 810E 单卡实测

本地 Qwen3.8-27B 的配置声明为 Qwen3_5ForConditionalGeneration。使用 BF16、仅文本、vLLM 0.33.0 + SAIL 0.33.0、默认图执行模式。详见 [逐 Token 到达时间、Worker 标记与设备区间](results/benchmark.json)。

| 请求 | TTFT (ms) | 客户端 Decode (tokens/s) | Trace |
| --- | ---: | ---: | --- |
| 无采集 1 | 62.21 | 38.62 | — |
| 无采集 2 | 63.28 | 38.46 | — |
| 无采集 3 | 65.86 | 38.53 | — |
| early | 553.16 | 36.51 | [Prefill](results/early/prefill_rank0.pt.trace.json.gz) · [1–4](results/early/decode_1_4_rank0.pt.trace.json.gz) |
| middle | 679.16 | 37.35 | [Prefill](results/middle/prefill_rank0.pt.trace.json.gz) · [128–131](results/middle/decode_128_131_rank0.pt.trace.json.gz) |
| primed | 669.40 | 35.43 | [Prefill](results/primed/prefill_rank0.pt.trace.json.gz) · [121–131](results/primed/decode_121_131_rank0.pt.trace.json.gz) |

下载压缩文件拖入 [Perfetto](https://ui.perfetto.dev/)，搜索 step_128_forward 和 step_128_sample。设备 span_ms 由主流 forward 标记开始到最长 sample 标记结束。next_start_ms 为相邻 forward 起点之差，最后一步无此字段。每个四步窗口有 3600 个设备 Kernel。

| 设备区间 (ms) | 第一个 | 第二个 | 第三个 | 第四个 |
| --- | ---: | ---: | ---: | ---: |
| early 1–4 | 26.702 | 25.553 | 25.559 | 25.555 |
| middle 128–131 | 26.788 | 25.641 | 25.634 | 25.633 |
| primed 128–131 | 25.955 | 26.281 | 26.485 | 26.493 |

三次基线速度中位数为 38.53 tokens/s。两次直接采四步的窗口首步均较慢。提前采集时第 121 步为 26.749 ms，第 122 步为 25.545 ms。第 128–131 步依然有波动，各采集条件只跑一次，无法单独确定原因。Prefill 导出在 Worker 内同步完成，明显放大了带采集请求的 TTFT。
