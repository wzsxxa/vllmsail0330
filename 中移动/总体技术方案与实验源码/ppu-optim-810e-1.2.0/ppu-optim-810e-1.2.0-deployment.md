# 新镜像部署指南 · vLLM-SAIL 推理优化扩展 1.2.0

**Qwen3.8-27B BF16 · 真武 ZW810E · 单机**

交付时提供 `ppu-optim-810e-1.2.0.zip` 即可。解压后运行 `install.sh`，它校验并安装 `dist/` 里的 wheel，使用底座已有的 vLLM、PyTorch 和驱动。wheel 已带四个原生算子库、量化校准数据及四条命令。源码、实测结果和验包工具也在 ZIP 内。安装后，原有 `vllm serve` 仍按原方式工作。

## 1　创建新容器

在平台选择匹配的 vLLM-SAIL 镜像，分配一张空闲的 ZW810E，按原有方式挂载 PPU 设备和以下文件。镜像、设备驱动和权重由使用方准备。

| 容器内的示例路径 | 应有的内容 |
|---|---|
| `/opt/vllm/.venv` | 底座的 Python 环境，安装时需要写入权限 |
| `/delivery/ppu-optim-810e-1.2.0.zip` | 交付 ZIP，可只读挂载 |
| `/models/Qwen3.8-27B` | 原实验模型，含 18 个 BF16 分片、索引、模型配置、分词器和聊天模板，可只读挂载 |

使用 Linux x86_64 和 CPython 3.12。验收机使用 Ubuntu 24.04、96 GiB ZW810E 和 PPU SDK `2.2.1-184ee6`。安装脚本按 Python 发行包版本核对四项依赖。

| 包 | 版本 |
|---|---|
| vllm | `0.33.0+v0.1.0.ppu2.2.1` |
| vllm-sail | `0.33.0+ppu2.2.1` |
| torch | `2.13.0+v0.1.0.ppu2.2.0` |
| triton | `3.7.0+v0.1.0.ppu2.2.0` |

## 2　安装一次

在新容器中进入空的可写工作目录，用 Bash 执行。根据实际挂载位置调整路径。镜像已预装扩展时直接进入第 3 节。

```bash
source /opt/vllm/.venv/bin/activate
ppu-smi
python -m zipfile -e /delivery/ppu-optim-810e-1.2.0.zip .
cd ppu-optim
bash install.sh
ppu-serve --version
```

应看到分配的卡，扩展版本应显示 `1.2.0`。推理扩展使用 `pip --no-index --no-deps` 离线安装。首次运行还可能触发底座的内核编译，请保留厂商 SDK、编译工具和可写缓存。可在解压目录另行执行 `python3 -I tools/verify_delivery.py` 核验包内文件与历史测试记录。

## 3　启动服务，发出第一条请求

**终端 A**　这里以空闲的 0 号卡为例。`--check` 预检后退出，最后一行启动前台服务。首次加载和预热可能需要几分钟。

```bash
source /opt/vllm/.venv/bin/activate
export MODEL=/models/Qwen3.8-27B
ppu-serve "$MODEL" --profile single --devices 0 --check
ppu-serve "$MODEL" --profile single --devices 0 --state-dir ./records
```

**终端 B**　在同一容器内另开终端，等待服务就绪，检查问答和流式响应，再调用 OpenAI 兼容接口。

```bash
source /opt/vllm/.venv/bin/activate
ppu-test --suite smoke --wait 1200
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b","messages":[{"role":"user","content":"17 乘 19 等于几？只回答数字。"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

预期 `choices[0].message.content` 包含 `323`。应用使用服务地址 `http://127.0.0.1:8000/v1` 和模型名 `qwen38-27b`。如果应用在另一个容器，服务启动时添加 `--host 0.0.0.0 --port 8000`，在平台配置受控的端口转发、访问范围与认证，应用改用平台分配的地址。

**确认优化生效**　终端 A 会显示本次记录目录。默认单卡模式的 `worker-0.json` 应有 `"status": "warmed"`、`"fused": 48`、`"projections": 256`、`"draft_vocab": 65536` 和 `"mtp_steps": 5`。这里的 5 是最大草稿长度。批次中调度 1–2 个请求时用五步，3–8 个请求时用三步，9–16 个请求时用一步。主模型保留完整输出头，草稿阶段使用缩小的输出头。

## 4　切回基线，或自动跑对照

本版单卡基线启用厂商原生两步 MTP，使用 BF16 和 FLASH_ATTN，不加载扩展 Worker。可用 `--dry-run` 查看启动参数。

在终端 A 按 Ctrl+C，等设备释放。手动切换时，保留相同权重、设备与调度限制，加入 `--baseline`，然后用终端 B 发出相同请求。

```bash
ppu-serve "$MODEL" --profile single --devices 0 --baseline
```

如果目标是验收，安装后可以直接执行以下命令。先关闭手动服务，每次使用新的输出目录。

```bash
source /opt/vllm/.venv/bin/activate
export MODEL=/models/Qwen3.8-27B
ppu-pair "$MODEL" --profile single --devices 0 --suite quick --reps 1 --output single-check
cat single-check/comparison.json
```

工具会先跑基线，关闭后再跑优化版，最后自动释放设备和端口。`quick` 各测一次单路和八路，适合验证流程。正式六档复测用 `ppu-pair "$MODEL" --profile single --devices 0 --output single-full`。如需持续服务，测试完成后重新运行第 3 节的启动命令。

要排除调整草稿长度带来的收益，可在两次独立对照中固定基线和优化版的 MTP 步数。固定步数时仍启用优化版的 BF16 投影、GDN 和草稿输出头优化。

```bash
ppu-pair "$MODEL" --profile single --devices 0 --fixed-mtp 2 --output fixed2-result
ppu-pair "$MODEL" --profile single --devices 0 --fixed-mtp 5 --output fixed5-result
```

在各自的 `comparison.json` 中，`single.single_decode.gain_pct` 是四档单路解码合计增幅，`single.aggregate.gain_pct` 是六档含首包的吞吐增幅。固定步数选项也适用于手动启动的 `ppu-serve`，两侧应使用相同值。详见[单卡验收报告](./ppu-optim-810e-1.2.0-report.md)。

## 5　切换到其他优化方向

下列各行独立使用。除文档 Agent 外，在对应命令末尾加 `--baseline` 即可得到本配置的 BF16 对照。最大总长度包含输入和输出。

| 场景 | 优化服务命令 | 适用条件 |
|---|---|---|
| 单卡 | `ppu-serve "$MODEL" --profile single --devices 0` | BF16 分块投影、GDN 融合与动态 MTP，最大总长 8,192 |
| 单机 TP4 | `ppu-serve "$MODEL" --profile tp --devices 2,3,14,15` | 跨组拓扑，卡号为示例 |
| 单机 TP8 | `ppu-serve "$MODEL" --profile tp --devices 4,5,6,7,8,9,10,11` | 跨组拓扑，卡号为示例 |
| INT8 | `ppu-serve "$MODEL" --profile int8 --devices 0` | INT8 加四位 KV，最大总长 4,608 |
| INT4 | `ppu-serve "$MODEL" --profile int4 --devices 0` | 四位权重解码，最大总长 4,608 |
| 长输入 | `ppu-serve "$MODEL" --profile prefill --devices 0` | 优先缩短长输入的首 token 等待，最大总长 32,832 |
| 64K 上下文 | `ppu-serve "$MODEL" --profile long --devices 0` | 保留 BF16 权重，增加缓存容量，最大总长 65,536 |
| 文档 Agent | `ppu-serve "$MODEL" --profile agent --devices 0` | 启动一次多模态服务，在客户端切换策略 |

多卡先执行 `ppu-smi topo -m`。列表前半组内部和后半组内部需有 ICN 连接，两组之间无直接 ICN。请按实际机器选卡。INT8、INT4 和 prefill 使用同一份原始 BF16 权重，启动时校验并在内存中转换，需要预留初始装载和转换显存。

文档 Agent 客户端需要 LibreOffice、UNO 和 X11。若缺少依赖，可在解压目录执行 `bash tools/install_office.sh`，需 Ubuntu 软件源和 root 权限，也可提前预置。服务启动后，在终端 B 运行以下命令。

```bash
source /opt/vllm/.venv/bin/activate
ppu-agent --check
ppu-agent --demo calc --baseline --output calc-base
ppu-agent --demo calc --output calc-opt
```

检查两个结果目录中的 `done.json` 和保存文件。示例会回读文件，`demo_verified` 应为 `true`。

## 6　让以后新建的容器直接带有扩展

运行中的容器安装一次后可反复启动服务。从原始镜像重新创建容器时需要重新安装。如果希望以后省去安装步骤，可在构建派生镜像时预装扩展。下面的 Dockerfile 示例以解压后的 `ppu-optim/` 为构建上下文，需要传入基础镜像引用 `BASE_IMAGE`，构建用户需要有权写入厂商 Python 环境。

```dockerfile
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY install.sh /opt/ppu-install/install.sh
COPY dist/*.whl dist/SHA256SUMS /opt/ppu-install/dist/
RUN PYTHON=/opt/vllm/.venv/bin/python bash /opt/ppu-install/install.sh
```

此片段沿用基础镜像的入口。部署时仍需挂载权重、分配设备，在平台上指定启动命令。平台没有自动激活虚拟环境时，可使用完整可执行路径。

```bash
/opt/vllm/.venv/bin/ppu-serve /models/Qwen3.8-27B --profile single --devices 0
```

需要卸载时先关闭服务，然后在安装扩展的 Python 环境中执行 `python -m pip uninstall ppu-optim-810e`。

**验证范围**　已在真武 ZW810E 上用独立 Python 环境完成安装、实机推理和同卡对照，使用本机经核验的厂商依赖。本版重点复测单卡推理，其他方向沿用已有配置。未另行启动全新 OCI 镜像，Dockerfile 供集成参考。实测数据见 ZIP 内的 `validation/index.html`，详细排错见 `docs/USAGE.md`。
