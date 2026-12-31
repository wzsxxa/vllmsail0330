# vLLM-SAIL 推理优化扩展 1.2.0

**[下载完整扩展包 ZIP](./ppu-optim-810e-1.2.0.zip?raw=true)** · [新镜像部署指南](./ppu-optim-810e-1.2.0-deployment.md) · [单卡实测报告](./ppu-optim-810e-1.2.0-report.md) · [文件校验值](./SHA256SUMS)

本版包含真武 ZW810E 上 Qwen3.8-27B 的单卡解码优化。启动 `single --baseline` 会启用厂商原生两步 MTP。优化版保留 BF16，使用分块权重布局、专用矩阵乘法、GDN 投影融合与数据整理、缩小的草稿输出头和按并发调整的 MTP 长度。主模型使用完整输出头验证草稿。

ZIP 包含安装脚本、wheel、源码、校准数据、四个方向的启动命令和单卡实测记录。已有匹配底座时也可[单独下载 wheel](./ppu_optim_810e-1.2.0-cp312-cp312-linux_x86_64.whl?raw=true)。使用方需提供匹配的 vLLM-SAIL 镜像、驱动和模型权重。

## 单卡推理实测

每行都在同一张卡上先后运行两套服务。单路解码速度合并原实验的四档单路负载，单位为 token/s。

| 对照 | 原生 | 优化 | 解码增幅 | 六档含首包吞吐增幅 |
|---|---:|---:|---:|---:|
| 原生两步 MTP → 动态 MTP | 56.82 | 85.77 | +50.95% | +39.51% |
| 双方固定两步 MTP | 56.86 | 75.65 | +33.03% | +27.73% |
| 双方固定五步 MTP | 63.14 | 85.61 | +35.58% | +30.94% |

默认策略下，首包可能更慢，可用 KV 容量也会减少。2048 输入、64 输出一档的端到端吞吐提升了 17.34%。具体收益随任务、并发和草稿接受率变化。

[实验过程](./ppu-optim-810e-1.2.0-experiments.md) · [逐档数据 CSV](./ppu-optim-810e-1.2.0-performance.csv) · [交互图表，下载后用浏览器打开](./ppu-optim-810e-1.2.0-results.html?raw=true)

## 启动和复测

在新容器的空目录放入 ZIP。激活厂商 Python 环境，按实际情况修改模型路径和卡号。

```bash
source /opt/vllm/.venv/bin/activate
python -m zipfile -e ppu-optim-810e-1.2.0.zip .
cd ppu-optim
python3 -I tools/verify_delivery.py
bash install.sh
export MODEL=/models/Qwen3.8-27B
ppu-serve "$MODEL" --profile single --devices 0 --check
```

下列命令任选一条。手动切换前请先停止当前服务并等设备释放。配对测试会依次启动并关闭两套服务，每次需指定新的输出目录。

```bash
# 基线，原生两步 MTP
ppu-serve "$MODEL" --profile single --devices 0 --baseline

# 完整单卡优化
ppu-serve "$MODEL" --profile single --devices 0

# 自动复测默认策略
ppu-pair "$MODEL" --profile single --devices 0 --output single-result

# 双方固定两步 MTP
ppu-pair "$MODEL" --profile single --devices 0 --fixed-mtp 2 --output fixed2-result
```

ZIP 解压后的 `src/ppu_optim/` 包含投影内核 `packed.py`、投影接入 `projections.py`、GDN 优化 `fusion.py` 与 `gdn_layout.py`、草稿输出头 `compact.py` 和调度配置 `profiles.py`。原版交付物保留在 [1.1.0 目录](../ppu-optim-810e-1.1.0/)。
