# Qwen3.8-27B 的单 Token GDN 索引缓存

实验只针对 PPU 版 vLLM 0.33.0、SAIL 0.33.0 的 Qwen Gated DeltaNet packed PLA decode 路径。SAIL 在 `vllm_sail/patch/enhancement/attention/gdn.py` 中将 `torch.arange(B + 1, device=a.device, dtype=torch.int32)` 传给 PLA，表示每条序列在打包输入中的边界。单请求普通 Decode 时 B 为 1，48 层都可以使用同一份 [0, 1]。

[缓存 Worker](cache_worker.py) 在设备初始化后、图捕获前构造设备张量。仅在 Qwen GDN 消费者模块中替换 packed decode 的函数引用。新函数复用原函数的字节码，仅在它自己的全局命名空间里将 torch 指向代理。只有相同设备、int32、单参数 2 的调用复用缓存，其他 arange 仍走原函数。全局 torch、模型权重、清零算子和厂商软件包文件均保持原样。切回原版 Worker 即可关闭。此方法依赖当前 SAIL 函数内部实现，升级后需重新核对调用点。

## 复现

从本目录运行。依赖同仓库 ../ppu-profiler 的 WindowWorker。使用厂商 Python 环境及一张空闲卡。两个模式单独启动服务，结束后自动关闭。若已有 .local 目录，请先将其改名备份，以免混用实验结果。

```bash
export MODEL=/path/to/Qwen3.8-27B
export CUDA_VISIBLE_DEVICES=2
PYTHONPATH="$PWD/../ppu-profiler:${PYTHONPATH:-}" python check_pla.py
bash run.sh base
bash run.sh cached
python compare.py
```

- [独立检查](check_pla.py) 使用 BF16 输入与 dt_bias、FP32 A_log 和状态。B=1 验证缓存，B=2 验证回退。每组连续 8 步检查输出、更新后的状态和缓存内容。早期测试误用 FP32 dt_bias，在 B=2 观察到 NaN。改为与模型一致的 BF16 后才通过有限值与相等检查。
- [请求脚本](bench.py) 先做 32 Token 预热，再对五个不同的 24 Token 输入各做一次 256 Token 贪心生成。原版和缓存版的输入一一对应。客户端用 255 个 SSE 到达间隔估计平均 TPOT。带采集的两次请求只用于比对结果和分析 Kernel。
- [对比脚本](compare.py) 比较每次请求的输出 Token ID 序列 SHA-256，按设备 forward 标记切分 1–4、128–131 步。paired 统计紧接着 packed Delta Kernel 的 arange。span_us 从首个 Kernel 开始到末个 Kernel 结束。原始日志保存在 .local，发布的 Trace 去除了机器名和编译路径。

## 810E 实测结果

[逐请求数据和全部 8 步的算子统计](results/comparison.json) · [独立验证](results/pla-check.txt)

| 模式 | 无采集中位 TPS | 中位 TPOT | 每步 Kernel | 每步 arange | Trace |
| --- | ---: | ---: | ---: | ---: | --- |
| 原版 | 38.5850 | 25.9168 ms | 900 | 49 | [1–4](results/base/decode_1_4_rank0.pt.trace.json.gz) · [128–131](results/base/decode_128_131_rank0.pt.trace.json.gz) |
| 缓存 | 38.5581 | 25.9349 ms | 852 | 1 | [1–4](results/cached/decode_1_4_rank0.pt.trace.json.gz) · [128–131](results/cached/decode_128_131_rank0.pt.trace.json.gz) |

7 对请求共 1792 个输出 Token 全部一致。每步仍有 48 次 packed Delta 计算。可用 Perfetto 放大 Stream 1，搜索 arange_cuda_out，对照 causal_conv1d_update 和 gating_delta 之间的变化。

跳过两个采集窗口各自的第一步，计算设备平均时间。第 2–4 步从 25.546 降到 25.477 ms，原先 48 个 arange 共约 56.95 µs。第 129–131 步从 25.693 升到 25.887 ms，同期 gemvt_op 合计从 23.410 升到 23.612 ms，变化量大于省下的 57.91 µs。没有测出 GEMV 波动的具体原因。

同一卡先跑原版再跑缓存版，每种模式一次服务启动、五次非采集请求。样本和顺序不足以证明稳定加速或退化。可确认的结果是重复 Kernel 被消除，当前数据不支持默认启用。
