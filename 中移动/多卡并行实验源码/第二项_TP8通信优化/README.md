# 第二项实验源码：TP8 通信优化

本目录保留多卡并行与分布式推理实验中，正式 34.97% 吞吐提升对应的最小源码和启动配置。

正式对照使用 PPU4 至 PPU11 共 8 张卡，部署一个 TP8 服务实例。基线和优化方案使用相同的模型、BF16 权重、卡组、调度参数和 HTTP 服务方式。

## 目录

```text
baseline/
  run_baseline.sh       原版 vLLM TP8 启动命令
optimized/
  run_optimized.sh      注入 Worker13 后的 vLLM TP8 启动命令
  compile.sh            编译通信动态库
  src/mpworker.py       继承 vLLM Worker 并替换指定 AllReduce
  src/peer13.py         peer 映射和动态库调用封装
  src/direct.cu         直接写入归约实现
  src/staged.cu         分片归约实现
```

## 基线

基线没有额外 Worker 或自定义通信库，直接运行 `vllm serve`。

```bash
export MODEL_PATH=/path/to/model
export CUDA_VISIBLE_DEVICES=4,5,6,7,8,9,10,11
bash baseline/run_baseline.sh
```

## 优化方案

先在匹配的厂商 PPU SDK 环境中编译动态库。

```bash
bash optimized/compile.sh
```

再启动服务。

```bash
export MODEL_PATH=/path/to/model
export CUDA_VISIBLE_DEVICES=4,5,6,7,8,9,10,11
bash optimized/run_optimized.sh
```

`run_optimized.sh` 默认使用 `cache/libmore256.so`、`MP13_ROWS=32` 和 `MP13_CUT=2`，对应正式 `ms8k` 记录。`Worker13` 初始化时先调用 vLLM 原始 Worker 的初始化流程，再取得 TP 设备通信对象。满足 BF16、二维、连续存储、最后一维为 5120 且行数不超过 32 等条件的 AllReduce 调用走自定义归约。其他张量继续调用 vLLM 原始 AllReduce。

优化方案仍然通过标准 `vllm serve` 提供服务。`parallel13.py` 等客户端测量脚本没有放入本目录，它们属于实验计时工具，服务本身不依赖这些脚本。

## 复现实验时的边界

- 需要厂商 PPU SDK、与记录匹配的 vLLM/PyTorch 环境和已准备好的模型
- 动态库按 PPU SDK 的编译器和目标架构生成，仓库不提交编译产物
- 该实现针对单机、固定 TP 组、BF16、连续二维张量和最后一维 5120 的归约路径
- 其他卡组、模型宽度、驱动版本或通信拓扑需要重新做正确性和性能核验
- 34.97% 是正式 13 类负载首轮的端到端结果，不能把不同卡组或两个 TP4 副本的结果与它相加
