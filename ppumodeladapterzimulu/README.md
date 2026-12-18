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
