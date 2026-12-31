# vLLM-SAIL 推理优化扩展 1.1.0

面向真武 ZW810E 上的 Qwen3.8-27B。请先准备匹配的 vLLM-SAIL 基础镜像、可用的设备和原始 BF16 模型权重。

**[下载完整 ZIP](./ppu-optim-810e-1.1.0.zip?raw=true)** · [新镜像部署指南](./ppu-optim-810e-1.1.0-deployment.md) · [实测报告，下载后用浏览器打开](./ppu-optim-810e-1.1.0-results.html?raw=true) · [文件校验值](./SHA256SUMS)

完整 ZIP 已含安装脚本、wheel、源码、校准数据、说明和实测记录。已有匹配环境时也可以[只下载 wheel](./ppu_optim_810e-1.1.0-cp312-cp312-linux_x86_64.whl?raw=true)。两种安装方式任选一种。

## 单卡快速启动

在下载了 ZIP 的可写目录中执行。将模型路径和卡号换成实际挂载路径和空闲卡号。

```bash
source /opt/vllm/.venv/bin/activate
python -m zipfile -e ppu-optim-810e-1.1.0.zip .
cd ppu-optim
bash install.sh
export MODEL=/models/Qwen3.8-27B
ppu-serve "$MODEL" --profile single --devices 0 --check
ppu-serve "$MODEL" --profile single --devices 0
```

在同一容器的另一个终端激活该环境后，运行 `ppu-test --suite smoke --wait 1200` 检查接口。服务默认监听 `127.0.0.1:8000`，模型名为 `qwen38-27b`。

## 同卡对照

先按 Ctrl+C 停止手动启动的服务，确认设备和端口已释放。回到第一个终端，选择下面一种方式。

- 手动启动基线可用 `ppu-serve "$MODEL" --profile single --devices 0 --baseline`。
- 自动对照可用 `ppu-pair "$MODEL" --profile single --devices 0 --output single-result`。工具会依次启动两套服务，测试后关闭，结果保存在 `single-result/comparison.json`。每次请用新的输出目录。

单机多卡通信、INT8 与 INT4、长输入、64K 上下文及文档 Agent 的启动命令和依赖见[部署指南](./ppu-optim-810e-1.1.0-deployment.md)。原始技术方案与精简实验源码在[上级目录](../)。
