# vLLM 0.33.0 与 SAIL 的 PPU 模型适配源码导读

本仓库用于阅读容器中已安装的 Python 源码。包含 vllm-sail 0.33.0+ppu2.2.1 的 Python 文件和 vllm 0.33.0+v0.1.0.ppu2.2.1 的部分实现。文件按安装路径保留，复制时已核对安装包 RECORD 中的 SHA-256。

## 从模型名找到 PPU 实现

1. 在 [vLLM 注册表](vllm/model_executor/models/registry.py) 搜索 `KimiK3ForConditionalGeneration` 和 `DeepseekV41ForCausalLM`。
2. 打开 [SAIL 插件入口](vllm_sail/__init__.py)，从 `register_out_of_tree` 跟到 [补丁安装](vllm_sail/patch/__init__.py) 和 [模型注册](vllm_sail/models/__init__.py)。
3. 对照 [SAIL 兼容性检查](vllm_sail/compat.py) 和 [补丁说明](vllm_sail/patch/README.md)，确认补丁适用的版本。

## 研究 Kimi K3.1 时先看什么

从 [K3 模型](vllm/models/kimi_k3/nvidia/model.py#L1568) 的 [forward](vllm/models/kimi_k3/nvidia/model.py#L1942) 和 [load_weights](vllm/models/kimi_k3/nvidia/model.py#L1991) 开始，分别跟进 [KDA](vllm/models/kimi_k3/nvidia/kda.py)、[MLA](vllm/models/kimi_k3/nvidia/mla.py) 和 [SAIL 对量化 MoE 的处理](vllm_sail/patch/enhancement/models/kimi_k3.py)。

研究稀疏注意力时，可对照 [DeepSeek V4.1 的 vLLM 实现](vllm/models/deepseek_v41)、[PPU 子类](vllm_sail/models/deepseek_v41/model.py) 和 [索引器补丁](vllm_sail/patch/enhancement/models/deepseek_v41_indexer.py)。需要另行验证选取 token 的规则、缓存布局和权重格式是否兼容。

本快照未实现 K3.1 适配，缺少完整运行依赖、编译算子和模型权重，不能单独启动推理。许可证和第三方声明见 [licenses](licenses)。
