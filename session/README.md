# 2026-12-18 · PPU 模型适配与 GemmModel 实验

[下载对话数据](2026-12-18.jsonl) · [实验代码](../ppumodeladapterzimulu/)

按时间顺序保留用户消息、进度更新和答复，截止到本次归档请求。已排除内部日志、工具调用和授权信息。会话附件链接已替换为文字。

---

**用户 · 07:15:13 UTC**

我现在有个想法我们讨论一下，就是首先当前环境其实是一个镜像启动的容器，包括vllm sail ， ppu相关的环境等。然后我有一个问题，因为这个镜像可能对于一些新出的模型是架构上不支持的，我想做的事情就是我能不能修改这个镜像去适配新模型的架构，先分析一下吧

---

**进度 · 07:15:17 UTC**

我先只读检查容器里的 vLLM、Sail、PPU 和镜像构建线索，看看新模型适配可能卡在哪一层，以及改动怎么保留下来。

---

**答复 · 07:17:06 UTC**

**完全可以，而且我初步检查了当前容器，发现这个环境具备自行适配新模型的基础。**

不过，我们需要把这个问题拆成两件事。

1. 如何让现有的 vLLM + SAIL + PPU 软件栈支持新的模型架构。
2. 如何将适配好的环境固化成一个新的镜像，方便后续部署。

我认为第一件事才是核心技术难点，第二件事相对容易解决。

## 一、当前环境分析

我刚才对容器进行了只读检查，当前环境如下。

| 组件 | 当前版本 |
|---|---|
| Python | 3.12.3 |
| vLLM | 0.33.0+v0.1.0.ppu2.2.1 |
| vLLM-SAIL | 0.33.0+ppu2.2.1 |
| PyTorch | 2.13.0+v0.1.0.ppu2.2.0 |
| Transformers | 5.16.1 |
| Triton | 3.7.0+v0.1.0.ppu2.2.0 |
| Flash Attention | 2.8.2（PPU 定制版） |
| Flash MLA | 2.1.0（PPU 定制版） |
| Deep GEMM | 1.1.0（PPU 定制版） |
| PPU 设备 | 可见 16 个设备节点 |

这里有一个非常重要的信息。

**当前环境是经过 PPU 厂商深度适配的推理软件栈。**

包括 PyTorch、Triton、vLLM、FlashAttention 等组件，都有厂商定制版本。

所以直接执行 `pip install -U vllm` 或者安装 GitHub 最新版 vLLM，存在破坏整个推理环境的风险。

但是，我们可以保留底层环境，在上层增加模型支持。

## 二、理解当前镜像的软件架构

根据我检查到的源码，当前环境可以大致理解为以下结构。

```text
┌───────────────────────────────────────────────┐
│              模型权重 / config.json            │
│         Kimi / DeepSeek / 其他新模型           │
├───────────────────────────────────────────────┤
│              Transformers                     │
│        模型配置、Tokenizer、Processor           │
├───────────────────────────────────────────────┤
│                  vLLM                         │
│    模型注册、模型实现、权重加载、推理调度         │
├───────────────────────────────────────────────┤
│                vLLM-SAIL                      │
│    PPU 平台适配、模型补丁、算子替换、性能优化     │
├───────────────────────────────────────────────┤
│     PyTorch / Triton / FlashMLA / DeepGEMM    │
│                PPU 定制版本                    │
├───────────────────────────────────────────────┤
│             PPU SDK / Driver                  │
├───────────────────────────────────────────────┤
│                  PPU 硬件                     │
└───────────────────────────────────────────────┘
```

实际运行中，SAIL 通过插件和补丁机制介入 vLLM 的多个执行环节。

越往上层修改，通常越容易。越往底层修改，对厂商 SDK 和硬件编程能力的依赖就越强。

### 当前可以直接研究和修改的源码

Python 环境位于：

```text
/opt/vllm/.venv/lib/python3.12/site-packages/
```

其中几个非常关键的目录：

```text
vllm/
├── model_executor/
│   ├── models/
│   │   └── registry.py       # 模型注册
│   └── layers/               # 模型基础组件
├── models/                   # 部分新模型实现
├── transformers_utils/       # 模型配置解析
└── v1/                       # 推理引擎

vllm_sail/
├── models/                   # PPU 专用模型实现
├── patch/                    # 对 vLLM 的补丁
├── attention/                # Attention 适配
├── model_executor/           # 模型执行适配
├── registry/                 # 注册机制
├── platform.py               # PPU 平台实现
├── _custom_ops.py            # 自定义算子接口
├── _C.cpython-312-*.so       # 编译后的底层算子
└── _moe_C.cpython-312-*.so   # MoE 底层算子
```

这意味着我们可以直接阅读、调试和修改相当大一部分实现。

编译好的 `.so` 文件则需要区别对待，目前还没有确认对应的 C++、PPU 算子源码是否可获得。

## 三、我发现 SAIL 本身就提供了很好的扩展基础

这是目前比较有价值的发现。

当前 SAIL 通过两个 vLLM 插件入口接入：

```python
vllm.platform_plugins
    ppu = vllm_sail:register

vllm.general_plugins
    ppu = vllm_sail:register_out_of_tree
```

在启动过程中，SAIL 会执行类似以下操作：

```python
vllm_sail.patch.install()

vllm_sail.registry.register()

register_model()
```

也就是说，厂商本身就在利用插件注册、模型继承和运行时补丁来实现 PPU 适配。

而且我已经在当前环境中找到了现成的案例。

例如 DeepSeek V4.1：

```text
vllm_sail/models/deepseek_v41/
├── model.py
├── flashmla.py
├── quant_config.py
└── dspark.py
```

以及：

```text
vllm_sail/patch/enhancement/models/
├── deepseek_v41.py
├── deepseek_v41_engram.py
├── deepseek_v41_indexer.py
├── deepseek_v41_int8.py
├── deepseek_v41_mega_mhc.py
└── kimi_k3.py
```

**我们可以参考厂商已有的适配方式，开发自己的模型扩展插件。**

甚至有机会在保持原镜像不变的情况下，实现新模型支持。

当然，具体能否完全通过独立插件实现，需要看新模型涉及哪些底层能力。

## 四、新模型适配到底有多难

这个问题取决于新模型与已有模型之间的架构差异。

我认为可以分为五个等级。

| 等级 | 不支持的原因 | 需要做的工作 | 难度 |
|---|---|---|---|
| L1 | 模型名称没有注册 | 增加模型注册、配置映射 | 低 |
| L2 | 模型配置或权重结构变化 | 修改配置解析、权重加载 | 较低 |
| L3 | 模型网络结构变化 | 实现新的模型层和 Forward | 中等 |
| L4 | 新的 Attention、KV Cache 或量化机制 | 修改推理后端、缓存管理、算子调用 | 高 |
| L5 | PPU 缺少必要的底层算子 | 开发或移植 Triton、C++、PPU Kernel | 很高 |

### L1、L2：比较容易自行解决

例如一个新模型沿用了原有模型的大部分实现，只是新增了一些配置字段，或者修改了模型的架构名称。

我们可以通过模型注册机制处理。

示意代码如下：

```python
from vllm import ModelRegistry

ModelRegistry.register_model(
    "NewModelForCausalLM",
    "my_ppu_plugin.models.new_model:NewModelForCausalLM",
)
```

然后实现对应的模型类。

前提是模型计算逻辑确实兼容。

### L3：有比较大的自主适配空间

例如新模型使用了以下已有组件的不同组合。

- MoE
- MLA
- Linear Attention
- RoPE
- RMSNorm
- Multi-Token Prediction

如果这些组件在当前 PPU 环境中已经实现，我们就可以尝试复用它们，重新组织模型的计算逻辑。

这部分主要涉及 Python、PyTorch 和 vLLM 的模型开发。

### L4、L5：真正的技术难点

假如新模型引入了全新的稀疏注意力机制，或者特殊的量化格式，就可能涉及以下内容。

- Attention Backend
- KV Cache 的内存布局
- Prefill 和 Decode 的计算逻辑
- 分布式通信
- 定制矩阵乘法
- Triton Kernel
- PPU 专用算子

这时候即使模型架构注册成功，也可能无法正确推理。

不过我们依然可以考虑分阶段实现。

第一阶段使用已有的通用算子实现正确性，第二阶段再逐步替换为高性能算子。

对于超大模型，还需要评估通用实现的显存占用和计算开销是否允许实际运行。

## 五、结合当前目录里的模型来看

我注意到当前 `/model` 目录下就有两个很适合分析的实例。

### 1. Kimi K3.1

当前 `/model/config.json` 中声明的是：

```json
{
  "architectures": [
    "KimiK31ForConditionalGeneration"
  ],
  "model_type": "kimi_k31"
}
```

而当前 vLLM 中已经注册的是：

```python
"KimiK3ForConditionalGeneration"
```

我搜索了当前安装的 vLLM、SAIL 和 Transformers Python 源码，没有找到 `KimiK31ForConditionalGeneration` 对应的明确实现或注册。

同时，当前模型配置中存在：

```json
{
  "dsa_config": {
    "index_topk": 2048,
    "index_head_dim": 128
  }
}
```

模型自己的配置代码也明确提到了 KDA + DSA 混合架构。

这就很有意思了。

| 能力 | 当前环境初步情况 |
|---|---|
| Kimi K3 基础架构 | 已有实现 |
| Kimi K3 PPU 适配 | 已有补丁 |
| Kimi K3.1 架构注册 | 未找到 |
| KDA + DSA 混合架构 | 需要进一步分析 |
| 稀疏注意力相关实现 | 已有其他模型可供研究 |
| 底层算子能否复用 | 待验证 |

**Kimi K3.1 很适合作为我们自主适配的第一个研究对象。**

它有现成的前代模型实现，也有其他模型的稀疏注意力适配案例可供参考。

但目前不能直接认定把 K31 改成 K3 就能运行。即便成功加载，也可能因为注意力计算逻辑不同而产生错误结果。

### 2. DeepSeek V4.1 Flash

当前另一个模型目录：

```text
/model/DeepSeek-V4.1-Flash-1214/
```

配置中声明了：

```json
{
  "architectures": [
    "DeepseekV41ForCausalLM"
  ],
  "model_type": "deepseek_v41"
}
```

这个架构在当前 vLLM 和 SAIL 中都已经找到了对应实现。

因此，它可以作为我们学习厂商如何适配新模型的一个非常好的源码案例。

具体权重版本、量化格式和运行参数是否完全兼容，还需要实际验证。

## 六、镜像应该怎么修改

我认为可以考虑三种方案。

### 方案 A：直接修改当前容器

直接修改：

```text
/opt/vllm/.venv/lib/python3.12/site-packages/
```

里面的 Python 源码，然后重新启动推理进程。

优点是开发和调试非常快。

缺点是：

- 容器重新创建后可能丢失修改。
- 容易污染原始环境。
- 多次修改后不容易追踪。
- 回滚比较麻烦。

适合早期验证。

### 方案 B：独立开发模型适配插件（我最推荐）

可以在持久化存储中建立一个独立项目。

```text
/model/ppu-model-adapter/
├── pyproject.toml
├── ppu_model_adapter/
│   ├── __init__.py
│   ├── registry.py
│   ├── models/
│   │   └── kimi_k31/
│   │       ├── config.py
│   │       ├── model.py
│   │       ├── attention.py
│   │       └── weight_loader.py
│   ├── patches/
│   └── ops/
├── tests/
├── scripts/
│   └── start.sh
└── Dockerfile
```

最终形成这样的结构：

```text
原始 PPU 镜像
    │
    ├── 原有 PyTorch
    ├── 原有 vLLM
    ├── 原有 SAIL
    ├── 原有 PPU SDK
    │
    └── 自研模型适配插件
            ├── Kimi K3.1
            ├── 后续 DeepSeek 新架构
            └── 其他新模型
```

我检查了一下当前文件系统。

```text
/model       fuse.aliyun-alinas-efc
/opt/vllm    overlay
```

说明 `/model` 是独立的挂载存储，而 `/opt/vllm` 位于容器的 overlay 文件系统中。

这非常适合把适配代码独立存放在 `/model` 下，容器重新创建后通过启动脚本加载。实际持久性取决于平台是否重新挂载同一份存储。

### 方案 C：基于原镜像构建自己的镜像

当方案 B 验证成功后，就可以进一步固化为新的镜像。

例如：

```dockerfile
FROM <原始PPU镜像>

COPY ppu-model-adapter /opt/ppu-model-adapter

RUN /opt/vllm/.venv/bin/python -m pip install \
    --no-deps \
    /opt/ppu-model-adapter
```

后续我们就可以维护自己的镜像版本。

```text
原始镜像
    │
    ├── 自研镜像 v1.0  支持 Kimi K3.1
    │
    ├── 自研镜像 v1.1  增加性能优化
    │
    └── 自研镜像 v1.2  支持其他新模型
```

当前容器中没有发现 Docker、Podman 命令和 Docker Socket，所以暂时无法确认能否直接在这个容器内部构建镜像。后续可以通过宿主机或者云平台提供的镜像构建能力完成。

## 七、有一个特别需要注意的版本限制

我检查了当前的：

```text
vllm_sail/compat.py
```

里面明确限制了 vLLM 版本：

```python
MIN_VLLM_VERSION = "0.33.0"
MAX_VLLM_VERSION_EXCLUSIVE = "0.34.0"
```

也就是说，当前 SAIL 要求：

```text
0.33.0 <= vLLM < 0.34.0
```

这进一步说明，如果未来上游 vLLM 已经支持某个新模型，我们优先考虑将对应模型的实现移植到当前版本中。

例如：

```text
新版上游 vLLM
       │
       │ 提取新模型实现
       ▼
适配当前 vLLM 0.33.0 接口
       │
       ▼
替换不兼容的 CUDA 专用算子
       │
       ▼
复用现有 PPU 算子
       │
       ▼
正确性验证
       │
       ▼
性能优化
```

这样有机会保留当前已经经过厂商适配的底层能力。

## 八、我建议我们接下来的研究路线

如果我们打算长期解决新模型支持滞后的问题，我建议把目标定为建立一套**自主的 PPU 模型适配能力**。

以当前的 Kimi K3.1 为例，可以分成以下几个阶段。

| 阶段 | 研究内容 | 预期成果 |
|---|---|---|
| 第一阶段 | 分析现有 Kimi K3 源码 | 弄清当前推理计算流程 |
| 第二阶段 | 对比 K3 与 K3.1 配置、权重 | 明确架构差异 |
| 第三阶段 | 分析 SAIL 和 DeepSeek 的 DSA 实现 | 判断底层算子复用程度 |
| 第四阶段 | 设计并开发独立适配插件 | 完成架构注册和计算实现 |
| 第五阶段 | 小规模计算及权重加载验证 | 确认计算逻辑正确 |
| 第六阶段 | 完整多卡推理测试 | 验证实际生成能力 |
| 第七阶段 | 精度、性能测试 | 确认可部署性 |
| 第八阶段 | 固化镜像 | 实现可重复部署 |

---

**我目前的判断是，这件事情非常值得做，而且已经具备了比较好的基础。**

当前环境中最有价值的三个条件是：

- 有可以直接阅读的 vLLM 和 SAIL Python 源码。
- 有厂商针对多个先进模型架构的适配案例。
- 有已经适配过 PPU 的 PyTorch、Triton 和大量高性能算子。

我们最大的未知数是新模型所需要的计算能力，有多少可以通过已有的 PPU 算子组合实现，有多少必须依赖厂商开发新的底层算子。

我建议下一步就拿当前的 **Kimi K3.1 做一次深入的架构差异分析**，先不修改任何环境，具体搞清楚它相对于当前支持的 Kimi K3 到底增加了什么、哪些源码需要修改、哪些算子能够复用，以及我们是否能够独立完成适配。

目前我只进行了环境和源码的只读检查，没有修改任何文件、安装依赖或启动模型。

---

**用户 · 07:24:19 UTC**

调研一下有没有在shell方便看代码的方法，

---

**进度 · 07:24:22 UTC**

我先看看容器里现成的工具，再查一下常用终端代码阅读工具的用法，重点看怎么从模型注册表跳到实现、查调用关系，以及浏览长文件。

---

**答复 · 07:25:43 UTC**

有，而且对于我们接下来研究 **vLLM、SAIL 和 PPU 源码**，我比较推荐在 Shell 中搭建一个轻量级的代码阅读环境，可以实现语法高亮、模糊搜索、代码预览、函数定位和多窗口阅读。

我检查了一下当前容器，已经有一些可用工具。

## 一、当前环境有哪些工具

| 工具 | 功能 | 当前状态 |
|---|---|---|
| `vim` | 代码阅读、编辑 | ✅ 已安装，精简版 |
| `rg` | 全局代码搜索 | ✅ 当前 Codex Shell 可用 |
| `pygmentize` | 代码语法高亮 | ✅ 已安装 |
| `tmux` | 终端分屏 | ✅ 已安装 |
| `code-server` | 浏览器版 VS Code | ✅ 已安装 |
| `bat` | 彩色代码阅读 | ❌ 未安装 |
| `fzf` | 交互式模糊搜索 | ❌ 未安装 |
| `fd` | 快速文件搜索 | ❌ 未安装 |
| `less` | 分页阅读 | ❌ 未安装 |
| `neovim` | 现代终端代码编辑器 | ❌ 未安装 |
| `ctags` | 函数、类定义跳转 | ❌ 未安装 |

## 二、推荐的几种方案

### 方案一：bat —— 最方便的代码阅读工具

项目地址：[sharkdp/bat](https://github.com/sharkdp/bat)

可以理解为增强版的 `cat`，支持：

- 语法高亮
- 行号显示
- 分页阅读（配合 less）
- 指定行范围
- 代码搜索（通过分页器）
- 多种颜色主题

使用方式非常简单。

```bash
bat model.py
```

只看第 100 到 200 行：

```bash
bat -r 100:200 model.py
```

效果大致如下：

```text
───────┬───────────────────────────────────────────
       │ File: model.py
───────┼───────────────────────────────────────────
  1568 │ class KimiK3ForConditionalGeneration(
  1569 │     nn.Module,
  1570 │     SupportsMultiModal,
  1571 │     ...
  1572 │ ):
  1573 │
  1574 │     def __init__(self, ...):
───────┴───────────────────────────────────────────
```

实际终端中会有彩色语法高亮。

**如果只是想舒舒服服地看代码，我最推荐这个。**

---

### 方案二：fzf + bat —— 交互式代码浏览

项目地址：[junegunn/fzf](https://github.com/junegunn/fzf)

这个组合非常适合我们目前的需求，因为 vLLM 和 SAIL 的源码文件非常多。

可以在终端里实现类似这样的界面。

```text
┌─────────────────────────┬────────────────────────────────┐
│ > kimi                  │ model.py                       │
│                         │                                │
│   kimi_k25.py           │ 1568 class KimiK3ForCondition  │
│ > kimi_k3/model.py      │ 1569     nn.Module,            │
│   kimi_k3/config.py     │ 1570     SupportsMultiModal,   │
│   kimi_k3/mha.py        │ 1571     ...                   │
│   kimi_k3/mtp.py        │ 1572 ):                        │
│                         │                                │
│                         │ 1574     def __init__(self):   │
│                         │ 1575         ...               │
└─────────────────────────┴────────────────────────────────┘
```

左侧搜索文件，右侧实时预览代码。

安装好之后，一条命令就可以实现：

```bash
fzf --preview 'bat --color=always --style=numbers {}'
```

如果再结合 `rg`，就可以搜索整个源码中的关键字并预览上下文。

例如搜索所有 `DeepseekV41ForCausalLM`：

```bash
rg -n --no-heading 'DeepseekV41ForCausalLM' vllm vllm_sail |
fzf --delimiter : \
    --preview 'bat --color=always --highlight-line {2} {1}' \
    --preview-window '+{2}-10'
```

这个对于追踪模型实现非常方便。

---

### 方案三：Neovim —— 在 Shell 中使用接近 IDE 的体验

项目地址：[Neovim](https://github.com/neovim/neovim)

如果后续我们需要长期修改 vLLM 源码，可以考虑搭建 Neovim。

搭配以下插件：

| 插件 | 功能 |
|---|---|
| Telescope | 全局搜索、文件搜索 |
| Neo-tree | 左侧文件树 |
| Treesitter | 语法高亮、代码结构分析 |
| Pyright | Python 定义跳转、引用查找 |
| lualine | 底部状态栏 |
| which-key | 快捷键提示 |

大致可以实现这样的效果：

```text
┌────────────────────┬─────────────────────────────────────┐
│ ▼ vllm             │ model.py                            │
│   ▼ models         │                                     │
│     ▼ kimi_k3      │  class KimiK3ForConditionalGeneration│
│       ▼ nvidia     │      ...                            │
│         model.py   │                                     │
│         mtp.py     │      def forward(self):             │
│         layers.py  │          ...                        │
│                    │                                     │
│ ▼ vllm_sail        ├─────────────────────────────────────┤
│   ▼ patch          │ kimi_k3.py                          │
│     ▼ enhancement  │                                     │
│       kimi_k3.py   │  @patch(...)                        │
│                    │  def patch_kimi_k3(...):             │
└────────────────────┴─────────────────────────────────────┘
```

配置好语言服务器后，可以使用类似这些操作：

| 快捷键 | 功能 |
|---|---|
| `gd` | 跳转到定义 |
| `gr` | 查看引用（可配置） |
| `Ctrl+o` | 返回上一个位置 |
| `K` | 查看函数说明 |
| `/` | 文件内搜索 |
| `Space + f + f` | 搜索文件（可配置） |
| `Space + f + g` | 搜索代码（可配置） |

适合真正进行源码开发，不过配置成本稍高。

---

## 三、当前容器不安装任何东西也能使用的方法

可以直接进入源码目录：

```bash
cd /opt/vllm/.venv/lib/python3.12/site-packages
```

### 1. 彩色查看 Python 源码

```bash
pygmentize -f terminal256 vllm_sail/__init__.py
```

### 2. 彩色查看指定行

```bash
sed -n '1568,1620p' vllm/models/kimi_k3/nvidia/model.py |
pygmentize -l python -f terminal256
```

### 3. Vim 只读打开并显示行号

```bash
vim -M -c 'set number' vllm_sail/__init__.py
```

直接跳到指定行：

```bash
vim -M -c 'set number' +1568 vllm/models/kimi_k3/nvidia/model.py
```

这条命令我已经在当前环境中验证过，可以直接定位到 Kimi K3 的模型类定义。

Vim 常用操作：

| 按键 | 功能 |
|---|---|
| `j` / `k` | 上下移动 |
| `Ctrl+d` | 向下半页 |
| `Ctrl+u` | 向上半页 |
| `gg` | 文件开头 |
| `G` | 文件结尾 |
| `1568G` | 跳转到第 1568 行 |
| `/forward` | 搜索 forward |
| `n` / `N` | 下一个 / 上一个匹配 |
| `:q` | 退出 |

### 4. 全局查找模型定义

```bash
rg -n 'class KimiK3ForConditionalGeneration' vllm
```

当前实际搜索结果：

```text
vllm/models/kimi_k3/nvidia/model.py:1568
vllm/models/kimi_k3/amd/model.py:57
```

查找所有 Forward 函数：

```bash
rg -n 'def forward' vllm/models/kimi_k3/
```

查找 SAIL 中所有针对 DeepSeek V4.1 的修改：

```bash
rg -in 'deepseek_v41' vllm_sail/
```

如果你的交互式 Shell 找不到 `rg`，可以使用 `grep -rn --include='*.py'`，因为当前检测到的 `rg` 来自 Codex 自身的工具目录。

## 四、还有一个现成的工具值得注意

我发现当前容器已经安装了 **code-server**。

```bash
/usr/local/bin/code-server
```

它可以让你通过浏览器使用 VS Code，支持文件树、代码搜索、插件、终端等功能。

如果当前云平台提供 Web IDE 或端口访问能力，这也是非常方便的方案。目前还没有检查它的运行状态及访问方式。

## 五、我的建议

针对我们后续研究 PPU 模型适配的需求，我建议先搭建一套轻量级 Shell 工具组合。

```text
bat          彩色代码阅读
fzf          交互式搜索
ripgrep      全局源码搜索
fd           文件搜索
less         分页阅读
tree         目录结构查看
tmux         终端分屏
```

然后可以进一步封装成几个简单的自定义命令，例如：

```bash
# 进入 vLLM 源码目录
vsrc

# 进入 SAIL 源码目录
ssrc

# 交互式浏览源码
codeview

# 全局搜索并实时预览
codesearch KimiK3

# 查找类定义
findclass DeepseekV41ForCausalLM

# 查看函数列表
funcs model.py

# 彩色查看指定代码
showcode model.py 100 200
```

这些命令可以统一放在 `/model/tools/` 下面，尽量采用独立二进制和 Shell 脚本，避免修改现有 PPU Python 环境，也方便容器重建后继续使用。

**我个人最推荐 `bat + fzf + rg + tmux` 这个组合。** 学习成本低，尤其适合在远程容器中阅读和追踪大型项目源码。

目前只完成了调研和现有工具验证，还没有安装软件或修改环境。

---

**用户 · 07:28:02 UTC**

我有个想法，就是你把需要看的代码push到https://github.com/wzsxxa/vllmsail0330吧

---

**进度 · 07:28:05 UTC**

我先确认 GitHub 仓库的可见性、写入权限和现有内容，再整理模型适配相关源码。会排除模型权重、凭据、日志和编译产物。

---

**进度 · 07:28:17 UTC**

目标仓库是公开的，当前没看到已有分支。我会保留两个包附带的许可证和第三方声明，并用插件管理技能检查有没有可用的 GitHub 写入渠道。

---

**进度 · 07:29:09 UTC**

源码和中文导读已经提交到本地，文件也通过了安装包哈希校验。推送时 Git 找不到 GitHub 登录凭据，我会提供连接入口，同时把本地仓库和可下载的备份保存好。

---

**答复 · 07:29:43 UTC**

代码已经整理完成并提交到本地 Git 仓库，**目前只差 GitHub 身份认证，尚未推送成功。**

目标仓库：[wzsxxa/vllmsail0330](https://github.com/wzsxxa/vllmsail0330)

### 已整理的内容

| 目录 | 内容 |
|---|---|
| `vllm_sail/` | 完整 SAIL Python 源码，包括 PPU 适配和补丁 |
| `vllm/models/kimi_k3/` | Kimi K3 模型实现 |
| `vllm/models/deepseek_v41/` | DeepSeek V4.1 模型实现 |
| `vllm/model_executor/` | 模型注册及部分相关组件 |
| `vllm/transformers_utils/` | 相关模型配置解析 |
| `vllm/v1/` | 部分稀疏注意力实现 |
| `licenses/` | 原始许可证及第三方声明 |
| `README.md` | 中文源码阅读指南 |

共 **512 个文件**，已排除模型权重、编译产物、缓存和运行日志。

### 本地仓库

```bash
cd /model/vllmsail0330
```

- 分支：`main`
- Commit：`d395e59`
- 已配置目标远程仓库
- Git 完整性校验通过

也可以直接下载 源码压缩包（会话内附件）。

### 下一步

请连接 GitHub，并授予 `wzsxxa/vllmsail0330` 仓库写入权限，我就可以继续推送。

另外，确认了一下你的目标仓库目前是**公开仓库**，推送后这些源码将可以被公开访问。

---

**用户 · 07:30:55 UTC**

了解，你直接帮我登录吧，需要我什么github信息么我告诉你

---

**进度 · 07:30:58 UTC**

我先检查 GitHub 连接状态和容器里的登录方式。如果需要你授权，我会给你浏览器入口。密码、验证码和访问令牌都不用发给我。

---

**答复 · 07:33:45 UTC**

✅ 已成功登录 GitHub 账号 `wzsxxa`，并完成代码推送，远程提交校验通过。

**仓库地址：[wzsxxa/vllmsail0330](https://github.com/wzsxxa/vllmsail0330)**

共上传 512 个文件，建议从以下几个入口阅读：

| 代码 | 内容 |
|---|---|
| [README](https://github.com/wzsxxa/vllmsail0330#readme) | 中文源码阅读指南 |
| [vllm_sail](https://github.com/wzsxxa/vllmsail0330/tree/main/vllm_sail) | 完整 SAIL Python 源码 |
| [SAIL 插件入口](https://github.com/wzsxxa/vllmsail0330/blob/main/vllm_sail/__init__.py) | PPU 适配机制 |
| [Kimi K3](https://github.com/wzsxxa/vllmsail0330/tree/main/vllm/models/kimi_k3) | 模型架构实现 |
| [DeepSeek V4.1](https://github.com/wzsxxa/vllmsail0330/tree/main/vllm_sail/models/deepseek_v41) | PPU 模型适配案例 |

仓库目前为公开状态，容器中的临时登录凭据已清除，原有推理环境未修改。

---

**用户 · 07:36:09 UTC**

好的，看到了，所以我听你的意思是，官方其实预留了扩展新模型的接口么

---

**答复 · 07:36:41 UTC**

是的，**vLLM 官方本身就设计了扩展机制，而 SAIL 正是利用这些机制实现 PPU 适配的。**

从我们刚刚上传的源码来看，至少有三个层次的扩展能力可以利用。

## 一、模型注册机制（Model Registry）

这是我们最直接可以利用的接口。

源码：[vllm/model_executor/models/registry.py](https://github.com/wzsxxa/vllmsail0330/blob/main/vllm/model_executor/models/registry.py)

vLLM 内部维护着一个模型注册表，可以简单理解成一个映射关系。

```python
{
    "KimiK3ForConditionalGeneration": KimiK3Model,
    "DeepseekV41ForCausalLM": DeepseekV41Model,
    "LlamaForCausalLM": LlamaModel,
}
```

当我们执行：

```bash
vllm serve /model
```

vLLM 会读取模型的 `config.json`，获取 `architectures` 字段，然后寻找对应的模型实现。

同时，vLLM 允许外部代码主动注册新的模型。

```python
from vllm import ModelRegistry

ModelRegistry.register_model(
    "KimiK31ForConditionalGeneration",
    "my_plugin.models.kimi_k31:KimiK31ForConditionalGeneration",
)
```

这意味着我们可以自己编写一个模型实现，注册给 vLLM 使用。

## 二、插件机制（Plugin System）

这也是我认为最有价值的地方。

源码：[vllm/plugins/__init__.py](https://github.com/wzsxxa/vllmsail0330/blob/main/vllm/plugins/__init__.py)

vLLM 提供了插件加载机制，允许第三方 Python 包在 vLLM 启动时加载自己的代码。

当前 SAIL 就注册了两个插件入口。

```toml
[project.entry-points."vllm.platform_plugins"]
ppu = "vllm_sail:register"

[project.entry-points."vllm.general_plugins"]
ppu = "vllm_sail:register_out_of_tree"
```

分别负责：

| 插件入口 | 作用 |
|---|---|
| `vllm.platform_plugins` | 注册新的硬件平台 |
| `vllm.general_plugins` | 执行扩展逻辑，包括注册模型、安装补丁 |

我们完全可以参考这种方式，开发一个自己的 Python 包。

```toml
[project.entry-points."vllm.general_plugins"]
my_models = "my_models:register"
```

然后在 `my_models/__init__.py` 中：

```python
def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "KimiK31ForConditionalGeneration",
        "my_models.kimi_k31:KimiK31ForConditionalGeneration",
    )
```

理论上安装之后，就可以继续使用原来的启动方式，前提是模型实现、配置解析和底层算子都已适配。

## 三、SAIL 自己的 Patch 机制

这部分更加灵活。

源码：

- [SAIL 启动入口](https://github.com/wzsxxa/vllmsail0330/blob/main/vllm_sail/__init__.py)
- [Patch 实现](https://github.com/wzsxxa/vllmsail0330/blob/main/vllm_sail/patch/utils.py)
- [Patch 使用说明](https://github.com/wzsxxa/vllmsail0330/blob/main/vllm_sail/patch/README.md)
- [具体模型补丁](https://github.com/wzsxxa/vllmsail0330/tree/main/vllm_sail/patch/enhancement/models)

SAIL 除了注册模型，还会在运行时替换 vLLM 中已有的函数、方法和类。

举个简化的例子。

假设原始 vLLM 有一个 Attention 实现：

```python
class Attention:
    def forward(self, x):
        return cuda_attention(x)
```

SAIL 可以在运行时将其替换为：

```python
def ppu_forward(self, x):
    return ppu_attention(x)

Attention.forward = ppu_forward
```

这样就能改变原有模型的执行逻辑。

需要注意的是，这套 Patch 框架属于 SAIL 自己的实现，兼容性比 vLLM 的公开插件接口更加依赖具体版本。

## 四、我们可以在现有架构上再扩展一层

我设想的最终结构是这样的。

```text
                 vLLM 启动
                     │
              官方插件加载机制
                     │
         ┌───────────┴────────────┐
         │                        │
    vllm_sail                我们自己的插件
    厂商提供                   ppu_models
         │                        │
    ┌────┴────┐             ┌─────┴─────┐
    │         │             │           │
 PPU 平台   算子适配      新模型注册    自定义补丁
    │         │             │           │
    │         │          Kimi K3.1    新架构适配
    │         │             │           │
    └─────────┴─────────────┴───────────┘
                     │
              现有 PPU 软件栈
                     │
                  PPU 硬件
```

两个插件之间的加载顺序、注册冲突和依赖关系需要实际验证。

如果这个方案可行，我们甚至可以做到：

```bash
# 原有镜像启动后
pip install ./ppu_models
```

然后就具备我们新增的模型支持能力。

## 五、但这里有一个非常重要的区别

**有扩展接口，不代表任何新模型都可以直接适配成功。**

以 Kimi K3.1 为例：

| 需要解决的问题 | 能否通过扩展机制解决 |
|---|---|
| 新模型名称注册 | ✅ 可以 |
| 新模型配置解析 | ✅ 通常可以 |
| 新模型权重加载 | ✅ 可以自行实现 |
| 新模型网络结构 | ✅ 可以自行实现 |
| 新的 Attention 计算逻辑 | 🟡 取决于已有算子 |
| 新的 KV Cache 管理方式 | 🟡 可能需要深入修改引擎 |
| PPU 不支持的底层硬件算子 | 🔴 可能需要开发 Kernel 或厂商支持 |

所以，我们真正应该研究的问题是：

**能否利用 vLLM 官方提供的扩展机制，加上 SAIL 已经提供的 PPU 计算能力，独立实现对新模型的支持。**

从目前的源码来看，这条技术路线是成立的。下一步最值得研究的就是 SAIL 如何通过继承、注册和 Patch 完成 DeepSeek V4.1 的适配，然后尝试把这套方法应用到 Kimi K3.1 上。

---

**用户 · 07:42:41 UTC**

所以我们完全可以在容器里写代码，在容器里编译，然后实时在容器里就能看到效果么

---

**答复 · 07:43:09 UTC**

**对，完全可以在当前容器里形成一套开发、调试、验证的闭环。** 而且很多情况下，连编译都不需要。

## 一、不同代码的修改生效方式

| 修改内容 | 是否需要编译 | 如何生效 |
|---|---|---|
| 模型注册 | 不需要 | 重启推理进程 |
| 模型配置解析 | 不需要 | 重启推理进程 |
| Python 模型架构 | 不需要 | 重启推理进程 |
| 权重加载逻辑 | 不需要 | 重启推理进程 |
| SAIL Python 补丁 | 不需要 | 重启推理进程 |
| Triton 算子 | 通常自动 JIT 编译 | 重新执行对应算子 |
| C++ / PPU 自定义算子 | 需要 | 编译并重新加载 |
| PPU 驱动 | 通常涉及宿主机 | 取决于厂商环境 |

当前容器是否具备完整的 PPU 原生算子编译工具链，还需要进一步检查。

## 二、实际开发流程

我们可以直接在容器内进行这样的操作。

```text
       当前运行中的容器
┌──────────────────────────────┐
│                              │
│    编写新模型代码              │
│           ↓                  │
│    注册模型 / 添加补丁         │
│           ↓                  │
│    启动测试脚本                │
│           ↓                  │
│    查看日志、输出、显存占用     │
│           ↓                  │
│    修改代码                   │
│           ↓                  │
│    再次运行测试                │
│           ↓                  │
│    验证成功 → Git Push        │
│                              │
└──────────────────────────────┘
```

整个过程不需要重新构建镜像，也不需要重新创建容器。

这里的实时生效主要指修改后重新运行相关进程。已经加载模型的 vLLM 服务通常不会自动热更新 Python 源码。

## 三、推荐使用 Editable Install 开发模式

假设我们创建一个自己的项目：

```text
/model/ppu-model-adapter/
├── pyproject.toml
├── ppu_model_adapter/
│   ├── __init__.py
│   ├── models/
│   │   └── kimi_k31.py
│   ├── patches/
│   └── ops/
└── tests/
```

只需要安装一次：

```bash
pip install -e /model/ppu-model-adapter --no-deps
```

这里的 `-e` 就是开发模式。

以后我们直接修改项目里的 Python 源码，新启动的 Python 进程就可以读取修改后的实现，通常不需要重复安装。

## 四、甚至不需要每次都加载完整模型

这个对我们尤其重要，因为当前模型的权重规模非常大，每次修改代码都重新加载全部权重，开发效率会很低。

我们可以把测试拆分成多个阶段。

| 测试阶段 | 是否需要完整权重 | 验证内容 |
|---|---|---|
| 模型注册测试 | 否 | vLLM 能否识别新架构 |
| 配置解析测试 | 否 | 能否正确解析 config.json |
| 模型结构测试 | 否 | 能否构造缩小版模型 |
| 单算子测试 | 否 | Attention、MoE 等计算是否正确 |
| 单层测试 | 否 | 一层 Transformer 能否运行 |
| 权重加载测试 | 可使用部分权重 | 权重名称和维度是否匹配 |
| 完整推理测试 | 是 | 实际模型能否正确生成 |
| 性能测试 | 是 | 吞吐量、延迟、显存占用 |

例如我们要开发 DSA 算子，就可以单独写一个测试脚本。

```bash
python tests/test_dsa.py
```

修改实现后再次执行：

```bash
python tests/test_dsa.py
```

这样就可以快速迭代。

## 五、我建议的整体开发架构

```text
/model/                         挂载存储
│
├── vllmsail0330/               原始源码参考仓库
│
├── ppu-model-adapter/          我们自己的开发项目
│   ├── models/
│   ├── patches/
│   ├── ops/
│   └── tests/
│
├── DeepSeek-V4.1-Flash-1214/   模型权重
└── ...                         Kimi 模型权重

/opt/vllm/.venv/                原始运行环境
├── torch
├── triton
├── vllm
├── vllm_sail
└── ppu_model_adapter           开发模式安装
```

这样可以保留原厂环境，开发代码也能够独立进行 Git 版本管理。

等我们适配成功以后，再决定是否将项目固化到新镜像中。

---

**其实当前这个容器，已经可以作为我们的 PPU 模型适配开发环境来使用了。**

我建议下一步先做一个最小可行性实验：

1. 在容器里创建一个独立的 vLLM 插件。
2. 注册一个我们自定义的模型架构名称。
3. 验证 vLLM 能否自动发现插件。
4. 验证插件能否与 SAIL 同时工作。
5. 修改插件代码，验证重新运行后是否生效。

这个实验不需要加载几百 GB 的模型权重，也不需要修改原厂源码。

一旦跑通，就证明我们拥有了自主扩展模型架构的基本能力，接下来就可以正式研究 Kimi K3.1 的适配了。

---

**用户 · 07:47:16 UTC**

了解，你的意思是我们的适配代码完全可以在一个独立的项目写么

---

**答复 · 07:48:24 UTC**

**是的，而且我非常推荐独立项目的方式。**

我们可以把自己的适配项目理解为 vLLM 和 SAIL 之外的第三个 Python 包。

## 一、三个项目之间的关系

| 项目 | 维护方 | 职责 |
|---|---|---|
| `vllm` | vLLM 官方及厂商 | 推理引擎、调度、模型执行 |
| `vllm_sail` | PPU 厂商 | 硬件适配、算子优化 |
| `ppu_model_adapter` | 我们自己 | 新模型架构适配、功能扩展 |

三个项目独立维护，在运行时组合起来。

```text
             vllm serve /model
                     │
              vLLM 插件系统
                     │
          ┌──────────┴──────────┐
          │                     │
     vllm_sail          ppu_model_adapter
       厂商插件               自研插件
          │                     │
     PPU 硬件适配            新模型架构
     高性能算子              自定义计算逻辑
     已有模型优化            复用 SAIL 算子
          │                     │
          └──────────┬──────────┘
                     │
                 PPU 硬件
```

## 二、我们的项目可以怎样组织

例如新建一个独立的 Git 仓库：

```text
ppu-model-adapter/
├── pyproject.toml
├── README.md
├── ppu_model_adapter/
│   ├── __init__.py
│   ├── registry.py
│   │
│   ├── models/
│   │   ├── kimi_k31/
│   │   │   ├── config.py
│   │   │   ├── model.py
│   │   │   ├── attention.py
│   │   │   └── weight_loader.py
│   │   │
│   │   └── future_model/
│   │
│   ├── patches/
│   ├── ops/
│   └── utils/
│
├── tests/
├── scripts/
└── Dockerfile
```

以后每出现一个新模型，就可以在 `models/` 下增加对应的实现。

## 三、我们甚至可以直接继承原厂已有的模型

例如当前已经存在 Kimi K3 的实现，我们可以尝试在自己的项目中：

```python
from vllm.models.kimi_k3.nvidia.model import (
    KimiK3ForConditionalGeneration,
)


class KimiK31ForConditionalGeneration(
    KimiK3ForConditionalGeneration
):
    # 在这里实现 K3.1 的架构差异
    ...
```

然后注册：

```python
from vllm import ModelRegistry


def register():
    ModelRegistry.register_model(
        "KimiK31ForConditionalGeneration",
        "ppu_model_adapter.models.kimi_k31.model:"
        "KimiK31ForConditionalGeneration",
    )
```

通过 `pyproject.toml` 声明插件入口：

```toml
[project.entry-points."vllm.general_plugins"]
ppu_model_adapter = "ppu_model_adapter:register"
```

以上是扩展机制的示意代码。K3.1 实际需要重写哪些模块，还要根据架构差异分析。

## 四、以后部署也会非常方便

假设未来我们已经完成了适配，拿到一台全新的 PPU 服务器，启动原厂镜像后，理想情况下只需要：

```bash
git clone <我们的适配项目仓库>

cd ppu-model-adapter

pip install -e . --no-deps
```

然后正常启动：

```bash
vllm serve /model
```

vLLM 自动发现我们的插件并加载对应模型实现。

## 五、独立项目最大的价值

- **原厂环境可以保持不变**，方便排查问题和回滚。
- **独立进行 Git 版本管理**，方便多人协作。
- **可以复用厂商已经实现的 PPU 算子**，减少重复开发。
- **可以跨镜像迁移**，适配不同版本的软件栈。
- **可以逐步积累模型支持能力**，形成自己的适配库。

当然，独立维护源码不代表完全独立于底层环境。遇到 vLLM 内部接口变化、SAIL 补丁冲突或者缺失的 PPU 算子，仍然需要针对性处理。

---

实际上，我们刚才上传到 GitHub 的 `vllmsail0330` 仓库就可以作为**原厂源码参考仓库**。

我建议后续再建立一个独立的开发仓库，例如：

```text
wzsxxa/vllmsail0330       原厂源码参考
wzsxxa/ppu-model-adapter  自研模型适配
```

**我们的长期目标可以是开发一个属于自己的 vLLM 扩展包，让新模型的支持进度不再完全取决于原厂镜像的发布时间。**

---

**用户 · 07:53:45 UTC**

这样吧，你直接在我们刚刚的项目下，新建一个ppumodeladapterzimulu就行。我们先来做一个很简单的事情吧，相当于demo跑通一下。你先把我说的那个目录建好然后push吧。注意后面你的改动都需要push这样我才能clone下来看到

---

**进度 · 07:53:48 UTC**

我会在 `vllmsail0330` 仓库根目录建 `ppumodeladapterzimulu/`，放一个 `.gitkeep` 让空目录能被克隆，然后推送并核对远端。这次先不加 demo 代码。

---

**用户 · 07:59:52 UTC**

我的思路是我们先把一个demo跑通，比如假设我们想在有个训好的模型权重，名字就叫gemmmodel， 然后他的权重就是一个矩阵，forward就是 对输入的向量进行矩阵乘法然后直接输出。维度的话就是2048*1024吧。对，你先把权重构建号，随机初始化就行，然后push到 adapter目录里吧。后面不要清空pinju了

---

**进度 · 08:00:17 UTC**

我会把 `gemmmodel` 的权重放进刚建的目录，按 `y = x @ W` 约定，输入 2048 维、输出 1024 维。先用固定随机种子生成 FP32 的 Safetensors 文件，验证读回和矩阵乘法后一起推送。凭据会留在容器内，放在仓库之外。

---

**用户 · 08:05:20 UTC**

你卡了么

---

**进度 · 08:05:49 UTC**

没卡住。权重已生成，读回和矩阵乘法测试都通过了。GitHub 在登录确认时断开连接，推送还没完成。我现在重试，这次会保留登录凭据。

---

**进度 · 08:10:23 UTC**

GitHub 已确认登录为 `wzsxxa`，凭据已保留在仓库外。推送时网络又断了一次，我正在重试，不需要你再授权。你也可以先下载权重和生成脚本（会话内附件）。

---

**答复 · 08:11:40 UTC**

已经推送成功，刚才是 GitHub 网络连接不稳定。

**[点击查看 gemmmodel 目录](https://github.com/wzsxxa/vllmsail0330/tree/main/ppumodeladapterzimulu/gemmmodel)**

```text
ppumodeladapterzimulu/
└── gemmmodel/
    ├── model.safetensors      # 随机初始化权重
    ├── generate_weights.py    # 权重生成脚本
    └── README.md
```

| 参数 | 值 |
|---|---|
| 权重维度 | 2048 × 1024 |
| 数据类型 | FP32 |
| 权重大小 | 8 MiB |
| 随机种子 | 42 |
| 计算方式 | `y = x @ weight` |

权重读回和矩阵乘法测试均已通过。尚未实现 vLLM 插件。

GitHub 凭据已按你的要求保留在容器内，后续代码改动我都会提交并推送到远程仓库。

---

**用户 · 08:13:27 UTC**

行，开始下一步吧，下一步是模型注册么

---

**进度 · 08:14:24 UTC**

对，下一步是模型注册。我会把 `gemmmodel` 做成独立插件，先验证 vLLM 能自动发现它、和 SAIL 一起加载，再用已提交的权重跑一次前向计算并推送。

---

**用户 · 08:14:51 UTC**

先别推送
我们先讨论吧

---

**答复 · 08:17:40 UTC**

好的，先讨论，暂时不修改代码、不推送。

我认为下一步确实是**模型注册**，不过我们需要先明确这个 Demo 最终要验证什么。

## 一、我们的 Demo 本身

目前已经有了一个非常简单的模型权重。

```text
输入向量 X        权重 W             输出向量 Y
[1, 2048]    ×   [2048, 1024]   =   [1, 1024]
```

模型实现本身可能只有几行代码。

```python
class GemmModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(2048, 1024)
        )

    def forward(self, x):
        return x @ self.weight
```

但我们真正想验证的是，如何让这个自定义模型融入现有的 vLLM + SAIL 环境。

## 二、我建议将整个 Demo 拆成六步

| 阶段 | 目标 | 验证内容 |
|---|---|---|
| 第一步 | 构建模型权重 | ✅ 已完成 |
| 第二步 | 注册模型 | vLLM 能否发现我们的自定义架构 |
| 第三步 | 实现模型 | vLLM 能否解析并实例化模型类 |
| 第四步 | 加载权重 | 能否读取 safetensors 权重 |
| 第五步 | 执行推理 | 能否在 PPU 上正确完成矩阵乘法 |
| 第六步 | 接入推理引擎 | 能否通过 vLLM 的请求和调度机制执行 |

每一步都可以独立验证。

## 三、第二步模型注册具体做什么

我设想我们的项目结构如下。

```text
ppumodeladapterzimulu/
├── pyproject.toml
├── ppumodeladapter/
│   ├── __init__.py
│   ├── registry.py
│   └── models/
│       └── gemm.py
│
└── gemmmodel/
    ├── config.json
    ├── model.safetensors
    └── generate_weights.py
```

这里涉及三个关键部分。

### 1. 告诉 vLLM 我们有一个插件

通过 `pyproject.toml` 声明：

```toml
[project.entry-points."vllm.general_plugins"]
ppumodeladapter = "ppumodeladapter:register"
```

### 2. 告诉 vLLM 我们有一个新模型

```python
def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GemmModel",
        "ppumodeladapter.models.gemm:GemmModel",
    )
```

### 3. 告诉 vLLM 当前权重对应哪个架构

通过模型目录中的 `config.json`：

```json
{
    "architectures": ["GemmModel"],
    "model_type": "gemmmodel",
    "input_dim": 2048,
    "output_dim": 1024
}
```

这里的自定义 `model_type` 后续还需要适配配置解析机制。

最终形成这样的关系。

```text
             vLLM 启动
                 │
           发现外部插件
                 │
           执行 register()
                 │
       注册 GemmModel 架构
                 │
          读取 config.json
                 │
       architectures: GemmModel
                 │
         找到我们的 Python 类
                 │
             实例化模型
```

## 四、这里有一个值得提前讨论的问题

vLLM 本身是面向大模型推理的框架，它默认处理的输入输出与我们的 GEMM 模型存在差异。

| 环节 | 常规 vLLM 语言模型 | 我们的 GemmModel |
|---|---|---|
| 输入 | Token IDs | 浮点向量 |
| Embedding | 有 | 无 |
| Attention | 有 | 无 |
| KV Cache | 通常需要 | 不需要 |
| Forward | 多层网络计算 | 一次矩阵乘法 |
| 输出 | 隐藏状态、Logits | 浮点向量 |
| Sampling | 通常需要 | 不需要 |

因此我们这个 Demo 有两种深度可以选择。

**路线 A：验证模型扩展机制**

```text
vLLM 插件发现
    ↓
ModelRegistry 注册
    ↓
获取模型类
    ↓
加载权重
    ↓
PPU 执行矩阵乘法
```

**路线 B：验证完整推理引擎接入**

```text
vLLM 接收请求
    ↓
输入处理
    ↓
Scheduler 调度
    ↓
ModelRunner 执行
    ↓
GemmModel.forward()
    ↓
输出处理
    ↓
返回 1024 维向量
```

路线 B 可以研究 vLLM 的 Pooling Model 和自定义输入输出机制，需要额外的适配工作。

**我建议我们先走路线 A，再研究路线 B。**

而且第二步可以做得非常纯粹，甚至暂时不实现矩阵乘法，仅仅验证一个独立项目能否在完全不修改 vLLM 和 SAIL 源码的情况下，成功地把 `GemmModel` 注册到 vLLM 的模型注册表中。这样我们就能把整个扩展机制逐层搞清楚。

---

**用户 · 08:24:02 UTC**

有个问题，路线a我们要怎么验证我们的模型能正常走到最后一步矩阵乘法呢，因为现在看来似乎不能通过vllm接受请求的方式去调用了，还是仍然可以，先介绍一下吧

---

**答复 · 08:27:14 UTC**

其实这里有一个很关键的概念，**vLLM 的模型注册、模型执行、推理引擎、HTTP 服务是不同层次的能力，我们可以分别调用和验证。**

路线 A 完全可以走到最后一步矩阵乘法，而且可以验证模型确实是通过 vLLM 注册机制找到的。

## 一、先理解 vLLM 的执行层次

我们可以将 vLLM 的推理流程简化成以下结构。

```text
┌──────────────────────────────────────┐
│ HTTP API Server                      │
│ 接收外部 HTTP 请求                    │
├──────────────────────────────────────┤
│ LLM / AsyncLLM                       │
│ Python 推理接口                       │
├──────────────────────────────────────┤
│ EngineCore / Scheduler               │
│ 请求管理、批处理、调度                  │
├──────────────────────────────────────┤
│ Worker / ModelRunner                 │
│ 管理设备、组织模型输入、执行模型          │
├──────────────────────────────────────┤
│ ModelLoader                          │
│ 实例化模型、加载权重                    │
├──────────────────────────────────────┤
│ ModelRegistry                        │
│ 根据架构名称寻找模型实现                 │
├──────────────────────────────────────┤
│ GemmModel(nn.Module)                 │
│ forward()                            │
├──────────────────────────────────────┤
│ PyTorch / SAIL / PPU                 │
│ 实际的矩阵乘法计算                      │
└──────────────────────────────────────┘
```

这是方便理解的分层示意，各组件在实际运行中并非严格按图中的顺序调用。

我们可以从不同层次进入这个流程。

## 二、路线 A 怎么执行矩阵乘法

我们可以自己编写一个 `test_gemm.py`，作为测试入口。

整个过程如下：

```text
           test_gemm.py
                │
         加载 vLLM 插件
                │
         vLLM ModelRegistry
                │
        获取 GemmModel 类
                │
           实例化模型
                │
       加载 model.safetensors
                │
          将模型放到 PPU
                │
       构造随机输入 [1, 2048]
                │
          model.forward()
                │
           PPU 矩阵乘法
                │
         输出 [1, 1024]
                │
         与 CPU 结果比较
```

具体来说，可以分成以下几个步骤。

### 第一步：加载 vLLM 插件

```python
from vllm.plugins import load_general_plugins

load_general_plugins()
```

这一步会触发插件发现和注册，包括 SAIL 和我们自己的插件。

### 第二步：通过 vLLM 获取模型

核心思路是通过 `ModelRegistry` 解析模型类。

伪代码如下：

```python
from vllm import ModelRegistry

model_cls = resolve_from_registry("GemmModel")
```

这里的 `resolve_from_registry` 代表调用 vLLM 的模型解析接口，具体参数需要根据当前 0.33.0 版本实现确定。

我们不会在测试脚本里直接写：

```python
from ppumodeladapter.models.gemm import GemmModel
```

因为直接导入就绕过了我们想验证的模型注册机制。

### 第三步：实例化并加载权重

```python
from safetensors.torch import load_file

model = model_cls()

weights = load_file(
    "gemmmodel/model.safetensors"
)

model.load_state_dict(weights)
```

这里先使用 PyTorch 原生的权重加载方式。

### 第四步：在 PPU 上执行

当前 PPU 软件栈提供 CUDA 兼容接口，预计可以这样调用：

```python
model = model.to("cuda:0")

x = torch.randn(
    1, 2048,
    device="cuda:0"
)

with torch.inference_mode():
    y = model(x)

print(y.shape)
print(y.device)
print(y)
```

预期输出：

```text
torch.Size([1, 1024])
cuda:0
tensor([[...]], device='cuda:0')
```

这里的 `cuda:0` 在当前厂商适配环境中对应 PPU 设备。

### 第五步：验证计算正确性

我们还可以在 CPU 上执行一次参考计算。

```python
reference = x.cpu() @ weights["weight"]

torch.testing.assert_close(
    y.cpu(),
    reference,
    rtol=1e-4,
    atol=1e-4,
)
```

根据实际设备的 FP32 计算精度，可能需要调整容差。

最终我们希望看到这样的测试报告：

```text
[PASS] vLLM plugin discovered
[PASS] SAIL plugin loaded
[PASS] GemmModel registered
[PASS] GemmModel resolved
[PASS] Model initialized
[PASS] Weights loaded
[PASS] Model moved to PPU
[PASS] Forward executed
[PASS] Output shape: [1, 1024]
[PASS] Numerical correctness
```

以上是预期效果，目前还没有实际执行。

## 三、这样做到底用到了多少 vLLM 的能力

这是你这个问题中最值得关注的地方。

| 功能 | 路线 A | 路线 B |
|---|:---:|:---:|
| vLLM 插件发现 | ✅ | ✅ |
| vLLM 模型注册 | ✅ | ✅ |
| vLLM 模型类解析 | ✅ | ✅ |
| vLLM 配置管理 | 可选 | ✅ |
| vLLM 权重加载器 | 可选 | ✅ |
| PPU 实际计算 | ✅ | ✅ |
| vLLM ModelRunner | ❌ | ✅ |
| vLLM Scheduler | ❌ | ✅ |
| vLLM 请求批处理 | ❌ | ✅ |
| vLLM HTTP 服务 | ❌ | 可选 |

所以路线 A 可以证明我们具备独立扩展模型和在 PPU 上执行计算的能力，但还不能证明模型已经完全接入 vLLM 推理引擎。

另外，即使 SAIL 插件成功加载，普通的 `torch.matmul` 也可能直接由厂商 PyTorch 和底层数学库执行。不能仅凭这一点认定调用了 SAIL 的专用算子。

## 四、仍然可以通过请求的方式调用吗？

**可以考虑，而且这里其实还有一条中间路线。**

我们之前讨论的路线 A 和路线 B 之间，还可以增加一个阶段。

### 方式一：自己提供 HTTP 接口

例如用 FastAPI 包装我们的模型。

```python
@app.post("/gemm")
def gemm(request):
    x = torch.tensor(
        request.inputs,
        device="cuda:0"
    )

    with torch.inference_mode():
        y = model(x)

    return {"outputs": y.cpu().tolist()}
```

然后就可以通过 HTTP 请求调用：

```text
POST /gemm

{
    "inputs": [[0.12, 0.35, ..., 0.78]]
}
```

返回：

```json
{
    "outputs": [[0.23, 0.56, "..."]]
}
```

这样有了服务化调用能力，但请求调度由我们自己负责。

### 方式二：通过 vLLM 的 Python 推理接口

vLLM 除了大家熟悉的：

```python
llm.generate(...)
```

还有面向非生成任务的接口，例如：

```python
llm.encode(...)
llm.embed(...)
```

这类接口主要面向 Embedding、Pooling 等模型。

我们的 GEMM 模型具备一个很明显的特点：

```text
输入向量 → 计算 → 输出向量
```

从任务形式上看，它比自回归语言模型更接近向量输出型模型。

因此可以研究将其适配为 vLLM 的 Pooling Model，同时解决浮点向量输入、模型接口和输出处理的问题。

### 方式三：完整接入 vLLM Serve

最终可以考虑实现类似：

```bash
vllm serve ./gemmmodel --runner pooling
```

然后通过 HTTP 请求调用。

这是一个值得验证的目标。当前还不能确定原生接口是否能够直接满足任意 2048 维浮点向量输入的需求，需要进一步研究当前安装版本的输入处理和 ModelRunner 实现。

## 五、我现在更建议把实验划分成四个层次

```text
Level 1：模型注册
    │
    │ 证明外部插件可以扩展 vLLM
    ▼
Level 2：模型执行
    │
    │ 证明注册的模型可以在 PPU 正确计算
    ▼
Level 3：推理引擎接入
    │
    │ 证明 vLLM 可以调度和执行我们的模型
    ▼
Level 4：HTTP 服务
    │
    │ 证明可以通过外部请求调用模型
    ▼
完整闭环
```

我觉得我们这个 Demo 的最终目标应该尽量走到 Level 4，因为我们真正想研究的是如何自主适配未来的新模型。

**但第一阶段，我建议先完成 Level 1 和 Level 2，然后重点攻克 Level 3。**

从技术研究的角度来看，Level 3 才是这个 Demo 最有价值的部分。它会让我们真正理解 vLLM 对一个模型到底有哪些接口要求，以及一个独立开发的模型是如何被推理引擎接管和执行的。

---

**用户 · 08:28:09 UTC**

行，那先实现路线a吧，完整代码和验证代码写好后先push到github

---

**进度 · 08:28:15 UTC**

我会在 `ppumodeladapterzimulu` 里实现独立插件和验证脚本，用已提交的权重在 PPU 上跑通路线 A，核对 CPU 结果，再推送到 GitHub。

---

**进度 · 08:31:05 UTC**

已确认当前环境能加载 SAIL，也识别到了 `PPU-ZW810E`。插件已装到临时目录，验证脚本会从 vLLM 注册表取模型类，避免直接导入模型造成误判。

---

**用户 · 08:40:22 UTC**

情况如何，就是你中途发现的问题都要说出来，不要闷头做自己debug，debug的过程你也要说出来，包括你的思路

---

**进度 · 08:41:15 UTC**

路线 A 已经在 PPU 上跑通，四组输入都通过了，最大绝对误差为 `7.63e-6`。还没推送。

中途遇到三个问题。新建的虚拟环境看不到厂商 vLLM，所以我改用原解释器，只把插件装进临时目录。vLLM 0.33 解析模型类需要配置参数，我核对源码后用最小配置走已注册架构的解析路径。SAIL 启动时还提示 76 个上游算子不支持，首次计算也有缓存缺失警告。日志显示运行时随后写入了缓存，这次矩阵乘法结果也通过了 CPU 对照。

接下来我会核对一键脚本的复跑结果，把这些现象和验证边界写进 README，再推送。后续遇到影响方案或结果的问题，我会及时说明现象、排查依据和处理结果。

---

**进度 · 08:43:33 UTC**

一键脚本复跑通过，结果与第一次一致。GitHub 已返回 `main` 推送成功，但随后查询远端提交时 TLS 连接中断。我会单独重试查询，确认远端和本地指向同一个提交。

---

**答复 · 08:45:11 UTC**

**路线 A 已经完整跑通，并成功推送到 GitHub，远程提交校验通过。**

- [完整项目代码](https://github.com/wzsxxa/vllmsail0330/tree/main/ppumodeladapterzimulu)
- [验证脚本](https://github.com/wzsxxa/vllmsail0330/blob/main/ppumodeladapterzimulu/tests/verify_gemm.py)
- Commit：`d166d1f`

## 一、实际测试结果

在当前容器的 PPU-ZW810E 上进行了两次验证，全部通过。

| 验证项 | 结果 |
|---|---|
| SAIL 平台加载 | ✅ |
| 独立插件自动发现 | ✅ |
| GemmModel 注册 | ✅ |
| 通过 vLLM 注册表获取模型类 | ✅ |
| 加载 safetensors 权重 | ✅ |
| PPU 矩阵乘法 | ✅ |
| CPU 与 PPU 数值对比 | ✅ |
| 非法输入维度检查 | ✅ |

实际计算结果：

| 输入维度 | 输出维度 | 最大绝对误差 |
|---|---|---|
| `[2048]` | `[1024]` | 2.98e-7 |
| `[1, 2048]` | `[1, 1024]` | 2.68e-7 |
| `[8, 2048]` | `[8, 1024]` | 7.63e-6 |
| `[2, 3, 2048]` | `[2, 3, 1024]` | 6.44e-6 |

## 二、这次开发过程中遇到的问题

### 问题 1：新建虚拟环境无法找到 vLLM

我最初尝试创建一个独立虚拟环境，避免影响原厂环境。

结果发现即使启用 `--system-site-packages`，也无法直接找到原厂虚拟环境内的 vLLM。

原因是厂商的 vLLM 本身就安装在：

```text
/opt/vllm/.venv/
```

最终采用的方案是复用原厂 Python 解释器，将我们的插件临时安装到独立目录，通过 `PYTHONPATH` 加载。

这样既能使用厂商环境，又不会永久修改原有 Python 包。

### 问题 2：ModelRegistry 不能只传模型名称

之前我们讨论时设想可以直接调用：

```python
ModelRegistry.resolve_model_cls("GemmModel")
```

实际阅读当前版本源码后发现，它还要求传入 `model_config`。

我进一步检查了模型解析逻辑，发现对于已经明确注册的模型架构，这条路径只需要读取 `model_impl` 字段。

因此当前实现采用：

```python
cls, arch = ModelRegistry.resolve_model_cls(
    config["architectures"],
    SimpleNamespace(model_impl="vllm")
)
```

测试成功返回：

```text
<class 'ppumodeladapter.gemm.GemmModel'>
```

这个发现对后续研究很重要，因为它说明我们能够单独验证模型注册机制，无需先构造完整的推理引擎配置。

### 问题 3：SAIL 提示存在 76 个不支持的算子

实际运行中出现了这条日志：

```text
vllm-sail: stubbed 76 unsupported upstream op(s)
```

**这个现象值得我们后续重点关注。**

SAIL 对部分未支持的上游算子提供了占位实现。如果实际调用这些计算算子，可能抛出 `NotImplementedError`。

当前 GEMM 计算没有受到影响，但未来适配 Kimi K3.1 时，需要进一步确认相关算子的支持情况。

### 问题 4：PPU 首次执行出现算子缓存缺失

第一次运行时出现：

```text
No cache file exist
```

随后运行日志出现：

```text
Saved_file
```

说明运行时生成并保存了相应的缓存，最终矩阵乘法成功执行。

第二次运行也通过了验证。

## 三、你现在可以直接复现

在这个容器中执行：

```bash
cd /model/vllmsail0330/ppumodeladapterzimulu

bash verify.sh
```

就可以完成插件安装、模型注册、权重加载、PPU 计算及精度验证。

## 四、目前我们证明了什么

```text
独立开发的 Python 项目
          ↓
vLLM 官方插件机制          ✅
          ↓
vLLM ModelRegistry        ✅
          ↓
自定义 GemmModel          ✅
          ↓
加载自定义权重             ✅
          ↓
PPU 执行矩阵乘法           ✅
          ↓
数值正确性验证             ✅
```

整个过程中没有修改 vLLM 和 SAIL 的原厂源码。

目前尚未接入 vLLM 的 ModelLoader、ModelRunner、Scheduler 和 HTTP 服务，矩阵乘法由厂商 PyTorch 执行。

**后续我会把开发过程中的问题、报错、排查依据、解决方案和验证结果及时同步给你。** 尤其是涉及原厂框架限制和架构设计的发现，我会在发现时就提出来，方便我们一起讨论。

---

**用户 · 08:47:14 UTC**

class GemmModel(nn.Module): 这个相当于是我们自己定义的架构类么

---

**答复 · 08:49:03 UTC**

对，**`GemmModel` 就是我们自己定义的模型架构类。**

它和 vLLM 中的 `KimiK3ForConditionalGeneration`、`DeepseekV41ForCausalLM` 在概念上属于同一个层次，只不过我们的模型非常简单。

## 一、我们自己定义的架构

[gemm.py 源码](https://github.com/wzsxxa/vllmsail0330/blob/main/ppumodeladapterzimulu/src/ppumodeladapter/gemm.py)

```python
class GemmModel(nn.Module):

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()

        self.weight = nn.Parameter(
            empty(input_dim, output_dim, dtype=float32),
            requires_grad=False
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.shape[-1] != self.weight.shape[0]:
            raise ValueError(...)

        return x @ self.weight
```

这里主要做了两件事。

- `__init__` 定义模型有哪些参数、参数的形状是什么。
- `forward` 定义模型如何利用这些参数进行计算。

这两部分共同描述了我们的模型架构。

## 二、架构、配置、权重三者的关系

我们这个 Demo 恰好可以非常直观地解释这三个概念。

| 文件 | 作用 | 内容 |
|---|---|---|
| `gemm.py` | 模型架构 | 定义矩阵乘法计算逻辑 |
| `config.json` | 模型配置 | 定义输入输出维度、架构名称 |
| `model.safetensors` | 模型权重 | 存储矩阵中的具体数值 |

三者组合起来才形成可执行的完整模型。

```text
config.json
    │
    │ input_dim  = 2048
    │ output_dim = 1024
    ▼
GemmModel.__init__()
    │
    │ 创建一个 [2048, 1024] 的空参数
    ▼
model.load_state_dict()
    │
    │ 从 model.safetensors 填充参数
    ▼
GemmModel.forward()
    │
    │ Y = X @ W
    ▼
输出结果
```

## 三、和真正的大模型对比

假设我们把自己的模型逐渐复杂化。

**第一阶段：当前 GEMM 模型**

```python
def forward(self, x):
    return x @ self.weight
```

**第二阶段：增加多层网络**

```python
def forward(self, x):
    x = self.linear1(x)
    x = self.activation(x)
    x = self.linear2(x)
    return x
```

**第三阶段：增加 Transformer 结构**

```python
def forward(self, x):
    x = self.embedding(x)

    for layer in self.layers:
        x = layer(x)

    x = self.norm(x)
    return x
```

**第四阶段：引入更复杂的模型架构**

```python
def forward(self, x):
    x = self.embedding(x)

    for layer in self.layers:
        x = layer.attention(x)
        x = layer.moe(x)

    x = self.norm(x)
    return x
```

以上是简化的结构示意。

从模型开发的角度来说，我们现在已经在做和真正的大模型架构开发相同性质的事情了。

## 四、为什么继承的是 `nn.Module`，而不是 vLLM 的某个类？

这也是一个很关键的地方。

`nn.Module` 是 PyTorch 提供的模型基类，负责参数管理、子模块管理、设备迁移、权重加载等基础能力。

vLLM 中的很多模型也直接继承它。

例如当前环境里的 Kimi K3：

```python
class KimiK3ForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    ...
):
```

vLLM 会在 PyTorch 模型基础上要求额外的接口和能力，例如：

- 接收 `VllmConfig` 初始化模型
- `load_weights()` 加载权重
- 特定的 `forward()` 输入输出格式
- `compute_logits()` 计算生成所需的 Logits
- 分布式并行支持

具体要求取决于模型任务类型。

我们当前的 `GemmModel` 已经满足路线 A 的需求，后续接入完整推理引擎时还需要补充相应接口。

**所以回到最初的 Kimi K3.1 适配问题，本质上我们要做的事情之一，就是编写自己的 `KimiK31ForConditionalGeneration` 架构类，然后通过已经验证成功的插件机制将它注册给 vLLM。**

---

**用户 · 08:53:56 UTC**

如果我用profiler去观测，我理解你验证的时候是用三个tensor去forward吧， 那我在profile上我理解应该可以看到三个前向对应的色块， 即三次forwarddef forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.shape[-1] != self.weight.shape[0]:
            raise ValueError(f"Expected last dimension {self.weight.shape[0]}, got {x.shape}")
        return x @ self.weight 。

---

**答复 · 08:56:59 UTC**

对，你的理解是正确的。**如果我们对每一次 `forward()` 进行显式标记，那么在 Profiler 的时间线上就能看到对应的前向计算色块。**

不过当前验证代码实际上有 **4 次正常的 Forward 和 1 次异常输入测试**。

## 一、当前实际执行了几次 Forward

在 [verify_gemm.py](https://github.com/wzsxxa/vllmsail0330/blob/main/ppumodeladapterzimulu/tests/verify_gemm.py) 中：

```python
for shape in [
    (2048,),
    (1, 2048),
    (8, 2048),
    (2, 3, 2048)
]:
    x = torch.randn(shape, ...)
    result = model(x.to(device))
```

因此正常计算有四次。

| Forward | 输入 Shape | 输出 Shape | 计算量 |
|---|---|---|---|
| 第一次 | `[2048]` | `[1024]` | 4.19 MFLOPs |
| 第二次 | `[1, 2048]` | `[1, 1024]` | 4.19 MFLOPs |
| 第三次 | `[8, 2048]` | `[8, 1024]` | 33.55 MFLOPs |
| 第四次 | `[2, 3, 2048]` | `[2, 3, 1024]` | 25.17 MFLOPs |

还有一次输入维度为 2047 的异常测试，在执行矩阵乘法之前就会抛出异常。

## 二、Profiler 上理论上能看到什么

假设我们给每次 Forward 添加了标记，时间线大致如下。

```text
时间 ──────────────────────────────────────────────────────►

CPU
      ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐
      │Forward1│  │Forward2│  │Forward3│  │Forward4│
      └────────┘  └────────┘  └────────┘  └────────┘

PyTorch
      ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐
      │ matmul │  │ matmul │  │ matmul │  │ matmul │
      └────────┘  └────────┘  └────────┘  └────────┘

PPU Stream 0
         ┌────┐      ┌────┐      ┌──────────┐  ┌────────┐
         │GEMV│      │GEMM│      │   GEMM   │  │  GEMM  │
         └────┘      └────┘      └──────────┘  └────────┘
```

这是示意图，实际 Kernel 名称、数量和耗时取决于 PPU 底层实现。

## 三、这里需要区分三个层次的色块

我们写的这一行：

```python
return x @ self.weight
```

底层可能经历以下调用过程。

```text
GemmModel.forward()
        │
        ▼
    Tensor.__matmul__
        │
        ▼
    aten::matmul
        │
        ▼
    aten::mm / aten::mv
        │
        ▼
    PPU 数学计算库
        │
        ▼
    PPU Kernel
```

| 层次 | Profiler 中可能看到的内容 |
|---|---|
| Python 模型层 | `GemmModel.forward`，通常需要主动标记 |
| PyTorch 算子层 | `aten::matmul`、`aten::mm` 等 |
| PPU 硬件层 | 实际运行的 GEMM、GEMV Kernel |

**一次 Forward 不一定对应一个 PPU Kernel 色块。**

目前我们的 Forward 非常简单，只有一次矩阵乘法，所以非常适合用来研究这三个层次之间的对应关系。

## 四、我们可以主动标记每一次 Forward

例如使用 NVTX，在当前 PPU 兼容环境中需要验证采集工具是否支持该标记。

```python
for i, shape in enumerate(shapes):
    x = torch.randn(shape, device="cuda:0")

    torch.cuda.nvtx.range_push(
        f"GemmModel_Forward_{i}_shape_{shape}"
    )

    result = model(x)

    torch.cuda.nvtx.range_pop()
```

这样在支持 NVTX 的 Profiler 中，就有机会直接看到：

```text
GemmModel_Forward_0_shape_(2048,)
GemmModel_Forward_1_shape_(1,2048)
GemmModel_Forward_2_shape_(8,2048)
GemmModel_Forward_3_shape_(2,3,2048)
```

需要注意，NVTX 标记的是 CPU 侧代码范围，PPU Kernel 通常异步执行，两者的时间范围未必完全重合。

## 五、我建议我们下一步做一个专门的 Profiling 实验

暂时保留当前的 `verify_gemm.py`，另外增加一个独立的 `profile_gemm.py`。

为了方便观察，我们可以刻意设计三次计算量差异明显的 Forward。

| Forward | 输入 Shape | 理论计算量比例 |
|---|---|---|
| Forward 1 | `[128, 2048]` | 1 |
| Forward 2 | `[1024, 2048]` | 8 |
| Forward 3 | `[8192, 2048]` | 64 |

预期时间线大致如下：

```text
PPU Stream
    ┌──┐    ┌────────┐    ┌────────────────────────────┐
    │F1│    │   F2   │    │             F3             │
    └──┘    └────────┘    └────────────────────────────┘
```

实际耗时不会严格按照计算量比例增长，因为还受到硬件利用率、访存和 Kernel 启动开销的影响。

实验中还可以加入：

- Warmup 预热，排除首次编译和初始化开销。
- 提前将输入和权重放入 PPU，排除数据搬运干扰。
- NVTX 标记，区分每一次 Forward。
- 设备同步，方便观察计算边界。
- 单独采集计算阶段的 Profile。

**这个实验非常有价值。** 我们可以从自己编写的 Python 模型架构出发，一直追踪到 PPU 硬件上实际执行的 Kernel，把整条调用链真正观察清楚。

---

**用户 · 09:29:03 UTC**

把当前的会话文件提交到github吧 ， 放在session目录下
