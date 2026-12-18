# 路线 A · 用 vLLM 注册 GemmModel，在 PPU 上验证矩阵乘法

在仓库根目录执行以下命令。请使用能导入厂商 vLLM 和 SAIL 的 Python 环境，并确保第一张可见 PPU 可用。

```bash
cd ppumodeladapterzimulu
bash verify.sh
```

[verify.sh](verify.sh) 用当前解释器离线构建插件，安装到临时目录，通过 PYTHONPATH 暴露给测试进程。进程只启用 ppu 和 ppumodeladapter 两个插件，脚本退出后删除临时安装。无需重新生成权重。环境需已有 pip、setuptools、wheel、PyTorch、safetensors、vLLM 和 SAIL。

## 从注册到计算

1. [pyproject.toml](pyproject.toml) 在 vllm.general_plugins 声明入口。[register](src/ppumodeladapter/__init__.py) 将 GemmModel 映射到类的导入路径。
2. [验证脚本](tests/verify_gemm.py) 调用 load_general_plugins，确认 SAIL 平台和注册表中的架构。它读取 [config.json](gemmmodel/config.json)，通过 ModelRegistry.resolve_model_cls 获取模型类，未直接导入 GemmModel。
3. vLLM 0.33 对已注册名称的精确匹配只需要 model_impl。这里用 SimpleNamespace 提供该字段，跳过完整 ModelConfig、分词器和引擎初始化。配置文件由脚本自行读取。
4. 脚本用 PyTorch 严格加载 [FP32 权重](gemmmodel/README.md)，在 cuda:0 对应的 PPU 上调用 [模型](src/ppumodeladapter/gemm.py)。每组输出都与 CPU 双精度计算后转回 FP32 的结果比较，绝对与相对容差均为 1e-4。输入末维为 2047 时应抛出 ValueError。

## 实测与排查

在 vLLM 0.33.0+v0.1.0.ppu2.2.1、SAIL 0.33.0+ppu2.2.1、PPU-ZW810E 上得到以下结果。

| 输入 | 输出 | 最大绝对误差 |
| --- | --- | --- |
| [2048] | [1024] | 2.98e-7 |
| [1, 2048] | [1, 1024] | 2.68e-7 |
| [8, 2048] | [8, 1024] | 7.63e-6 |
| [2, 3, 2048] | [2, 3, 1024] | 6.44e-6 |

- 新建的虚拟环境可能找不到镜像里原有的 vLLM。本容器使用 /opt/vllm/.venv/bin/python。
- 本次 SAIL 启动提示 76 个上游算子没有实现。当前计算通过，无法据此判断其他算子是否可用。
- 首次执行出现离线缓存缺失提示，随后运行时写入了缓存。请检查进程退出码及所有 PASS 行，尤其是数值比较结果。

本例验证插件发现、架构解析和 PyTorch 在 PPU 上执行矩阵乘法。未使用 vLLM ModelLoader、ModelRunner、Scheduler 或 HTTP 服务，也没有验证 SAIL 专用 GEMM 算子。

## 在 PPU 时间线上查看三个 forward

运行 `bash verify.sh profile` 重新采集，或直接打开 [已采集的 Chrome Trace](profiles/gemm_ppu.json)。在 GitHub 下载原始 JSON 文件，拖入 [Perfetto](https://ui.perfetto.dev/)，搜索 `GemmModel.forward`。每次调用都有 CPU 和设备两个同名区间。展开设备的 stream 1 并放大第一个区间，可看到 GEMM 和 reduction 两次计算。

[采集脚本](tests/profile_gemm.py) 复用路线 A 的插件和权重加载逻辑。输入提前放到 PPU，每种尺寸预热 5 次，另用一次独立采集预热标记和 profiler。正式采集包含三次前向，每次用 record_function 和 NVTX 标记，在区间内同步设备。导出前检查三组结果和标记，移除主机名和本地文件路径。

CPU 区间包含提交与等待时间。设备区间覆盖该次前向的首个 Kernel 开始到末个 Kernel 结束，可能包含 Kernel 之间的空隙。三次调用各取一个样本，适合观察调用关系，无法据此估算稳定吞吐量。

| 本次采集输入 | CPU 区间 (µs) | PPU 区间 (µs) | Kernel 耗时 (µs) |
| --- | ---: | ---: | --- |
| [128, 2048] | 213.950 | 29.402 | GEMM 26.320 + reduction 2.760 |
| [1024, 2048] | 225.901 | 161.683 | GEMM 161.681 |
| [8192, 2048] | 1141.622 | 1090.166 | GEMM 1090.164 |

## 路线 B · 一层 RandomLM 与 vLLM Serve

初版尚未运行验证。请在厂商 vLLM 0.33 和 SAIL 环境中，从本目录执行以下命令。

```bash
bash scripts/serve_randomlm.sh
```

[启动脚本](scripts/serve_randomlm.sh) 默认在本机 8000 端口启动 vLLM，使用单卡、BF16、eager 模式、2048 上下文和 0.15 显存利用率。可通过 PORT 改端口。首次运行在 randomlm 下生成权重和 Tokenizer，临时安装插件并启用 ppu 与 ppumodeladapter。修改配置后请手动重新执行 `python randomlm/generate_weights.py`。

服务就绪后在另一个终端进入相同目录，按需选择单请求或并发请求。

```bash
python tests/request_randomlm.py --requests 1
python tests/request_randomlm.py --requests 8
```

[请求脚本](tests/request_randomlm.py) 调用 /v1/completions，忽略 EOS 并检查每个请求是否生成 32 个 Token。随机模型没有语言理解能力，可能输出乱码。并发请求成功只能证明服务处理了这些请求，确认是否同批执行还需查看调度日志或 Profile。

[模型](src/ppumodeladapter/randomlm.py) 独立注册 RandomLMForCausalLM，沿用 Llama 配置格式。仅支持 TP=1、PP=1。输入经词嵌入、一层预归一化 Decoder、RMSNorm、独立 LM Head 得到 logits。每层使用 8 个 Q 头、4 个 KV 头、RoPE、vLLM Attention 和 SwiGLU。KV Cache、调度和采样交给 vLLM。

[生成脚本](randomlm/generate_weights.py) 使用种子 42，权重按打包后的 QKV、gate/up 形状保存，归一化权重初始化为 1。8192 词表由字节级 BPE 和固定合并规则构造。生成的二进制权重和分词器文件不提交到 Git。
