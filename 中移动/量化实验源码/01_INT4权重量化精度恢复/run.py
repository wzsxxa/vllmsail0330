"""INT4 权重量化精度。默认在 C-Eval 上对照 BF16 和以下四种实现。
  w4       G64，组内峰值量化
  g32      G32，组内峰值量化
  aware    G64，输入通道缩放
  fit4     G32，输入通道缩放和三轮加权尺度重估
传入 --ceval /path/to/val.json 或用 --download 获取题集。

每次都启动一个独立的 BF16 对照。未传 --calibration 时按需采集 8 条合成输入。
decode 固定输入和输出各 128 token。speed 另含长输入与长输出。
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from int4_lab.data import prepare
from int4_lab.device import check_idle, check_owner, idle_card
from int4_lab.summary import summarize

ROOT = Path(__file__).resolve().parent
MODES = ("w4", "g32", "aware", "fit4")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", required=True, type=Path, help="本地 BF16 检查点")
    p.add_argument("--card", required=True, type=int, help="单张空闲 PPU 编号")
    p.add_argument("--port", type=int, default=28607)
    p.add_argument("--output", required=True, type=Path, help="尚未创建的新目录")
    p.add_argument("--variants", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument(
        "--tests", nargs="+", choices=("ceval", "gsm", "speed", "decode"), default=["ceval"]
    )
    p.add_argument("--ceval", type=Path, help="合并后的验证集 val.json")
    p.add_argument("--gsm", type=Path, help="GSM8K 原始 test.jsonl")
    p.add_argument("--download", action="store_true", help="缺少本地题集时才下载指定题集")
    p.add_argument("--calibration", type=Path, help="复用本实验同一检查点生成的校准目录")
    args = p.parse_args()
    args.model = args.model.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.card < 0 or not 1024 <= args.port <= 65535:
        p.error("请指定非负卡号和 1024 到 65535 之间的端口")
    if args.output.exists() or args.model in args.output.parents:
        p.error("--output 请使用模型目录外的新目录")
    if not (args.model / "model.safetensors.index.json").is_file():
        p.error("--model 需包含原始分片检查点及其索引")
    if any(len(v) != len(set(v)) for v in (args.tests, args.variants)):
        p.error("请勿重复指定方案或任务")
    if {"speed", "decode"}.issubset(args.tests):
        p.error("speed 已包含 decode 的三档负载，请只选其中一个")
    if "ceval" in args.tests and not (args.ceval or args.download):
        p.error("C-Eval 评分需要 --ceval /path/to/val.json 或 --download")
    if "gsm" in args.tests and not (args.gsm or args.download):
        p.error("GSM8K 评分需要 --gsm /path/to/test.jsonl 或 --download")
    return args


def wait_for_server(proc, port, log, card):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        check_owner(card, proc.pid)
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM 启动失败，详见 {log}")
        try:
            with client.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM 启动超时，详见 {log}")


def serve(args, env, mode, tasks):
    dest = args.output / mode
    dest.mkdir()
    log = dest / "service.log"
    local = dict(
        env,
        INT4_MODE=mode,
        RUN=mode,
        OUTDIR=str(dest),
        VLLM_CACHE_ROOT=str(args.output / "runtime" / "cache" / mode),
    )
    cmd = [
        "vllm",
        "serve",
        str(args.model),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--served-model-name",
        "zq16",
        "--language-model-only",
        "--attention-backend",
        "FLASH_ATTN",
        "--max-num-seqs",
        "16",
        "--max-model-len",
        "4608",
        "--max-num-batched-tokens",
        "4608",
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.84",
        "--no-enable-prefix-caching",
    ]
    if mode != "bf16":
        cmd.extend(["--worker-cls", "int4_lab.worker.LabWorker"])
    if mode == "capture":
        cmd.append("--enforce-eager")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    check_idle(args.card)
    print(f"启动 {mode}，日志 {log}", flush=True)
    with log.open("x") as stream:
        proc = subprocess.Popen(
            cmd,
            env=local,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            wait_for_server(proc, args.port, log, args.card)
            client = subprocess.Popen(
                [sys.executable, "-u", "-m", "int4_lab.client", *tasks],
                cwd=ROOT,
                env=local,
            )
            try:
                while client.poll() is None:
                    check_owner(args.card, proc.pid)
                    try:
                        client.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        continue
                if client.returncode:
                    raise subprocess.CalledProcessError(client.returncode, client.args)
            finally:
                if client.poll() is None:
                    client.terminate()
                    client.wait()
        finally:
            # 限定到本次启动的独立进程组，避免干扰其他推理服务。
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                except ProcessLookupError:
                    proc.wait()


def main():
    args = parse_args()
    with idle_card(args.card):
        execute(args)


def execute(args):
    runtime = args.output / "runtime"
    cal = (
        args.calibration.expanduser().resolve() if args.calibration else args.output / "calibration"
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (runtime / "raw").mkdir(parents=True)
    env = dict(
        os.environ,
        MODEL=str(args.model),
        PORT=str(args.port),
        Z=str(runtime),
        INT4_CAL_DIR=str(cal),
        GSM=str(runtime / "test.jsonl"),
        CUDA_VISIBLE_DEVICES=str(args.card),
        OMP_NUM_THREADS="4",
        VLLM_USE_AOT_COMPILE="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.getenv("PYTHONPATH")])),
    )
    prepare(args, runtime)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    if {"aware", "fit4"}.intersection(args.variants):
        if args.calibration is None:
            cal.mkdir()
            serve(args, env, "capture", ["capture"])
            check_idle(args.card)
            subprocess.run(
                [sys.executable, "-u", "-m", "int4_lab.calibrate"], cwd=ROOT, env=env, check=True
            )
        elif not all(
            (cal / f).is_file()
            for f in ("aware.jsonl", "calibration.safetensors", "calibration.sha256")
        ):
            raise FileNotFoundError(f"缺少校准统计文件 {cal}")
    serve(args, env, "bf16", args.tests)
    for mode in args.variants:
        serve(args, env, mode, args.tests)
        summarize(args.output, mode, args.tests)


if __name__ == "__main__":
    main()
