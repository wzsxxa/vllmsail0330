# INT4 权重量化精度恢复

用同一份 C-Eval 验证集比较普通 INT4 量化、缩小分组、输入通道缩放和加权尺度重估。`bf16` 是同一次运行中未经量化的服务。

| `--variants` | 组长 | 输入通道缩放 | 组内 scale |
| --- | ---: | --- | --- |
| `w4` | 64 | 无 | 组内绝对峰值除以 7 |
| `g32` | 32 | 无 | 组内绝对峰值除以 7 |
| `aware` | 64 | 有 | 缩放后的组内绝对峰值除以 7 |
| `fit4` | 32 | 有 | 从峰值开始做三轮加权重估 |

`g32` 和 `aware` 分别只改变 `w4` 的一项设置。要单独查看三轮重估的作用，可比较校准阶段 `refit4.jsonl` 中的 `before` 和 `after`。两者都固定 G32 和相同的通道缩放，记录的是留出输入的投影输出相对误差。整模型准确率由 C-Eval 独立测得。

## 运行

使用 Qwen3.8-27B 的本地 BF16 分片检查点、单张真武 810E 和配套的 Python 3.12、PyTorch 2.13、Triton 3.7、vLLM 与 vLLM SAIL 0.33、safetensors。TP=1，KV Cache 保持 BF16。自动下载 C-Eval 时还需 requests 和 pyarrow。

在本目录执行。`MODEL` 指向包含 `config.json` 和 `model.safetensors.index.json` 的模型目录，`CARD` 为已分配的空闲卡号，`OUT` 为尚未创建的新目录。默认使用本机端口 28607，可用 `--port` 更改。

```bash
python refit_example.py
python run.py --model "$MODEL" --card "$CARD" --output "$OUT" --download
```

第一条命令只需 Python 标准库，会打印一个 32 项分组的逐轮计算。第二条命令依次测量 BF16 和表中四个版本。已准备好题集时，把 `--download` 换为 `--ceval "$CE"`。`CE` 应为合并 52 个学科、共 1346 道验证题的 JSON 数组，字段包含 `subject`、`id`、`question`、`A` 至 `D` 和 `answer`。

## 代码与输出

1. [worker.py](int4_lab/worker.py) 在模型加载完成后调用 [weights.py](int4_lab/weights.py)，按 [targets.py](int4_lab/targets.py) 核对 64 层、256 个物理投影，仅转换内存中的权重。
2. [capture.py](int4_lab/capture.py) 和 [calib.py](int4_lab/calib.py) 采集 8 条合成输入。[calibrate.py](int4_lab/calibrate.py) 使用前 4 条选取缩放指数和计算统计量，后 4 条仅做留出评估。
3. [aware4.py](int4_lab/aware4.py) 给出逐输入通道缩放及逆缩放后激活的均方值。[refit4.py](int4_lab/refit4.py) 以均方值为权重，交替更新 INT4 码值和组内 scale，再按最终存储的 FP16 scale 重新编码。[lowbit.py](int4_lab/lowbit.py) 负责打包和前向。
4. [ceval.py](int4_lab/ceval.py) 评分，[summary.py](int4_lab/summary.py) 核对题号、输入和答案。`$OUT/<版本>/summary.json` 中 `before` 和 `after` 为答对题数，`loss` 为相对失分，即两者之差除以 `before`。

只测普通量化可指定 `--variants w4 g32`，此时跳过校准。复用校准时附加 `--calibration "$PREVIOUS/calibration"`，须使用同一检查点的 `aware.jsonl`、`calibration.safetensors` 和 `calibration.sha256`。每次运行均使用新输出目录。
