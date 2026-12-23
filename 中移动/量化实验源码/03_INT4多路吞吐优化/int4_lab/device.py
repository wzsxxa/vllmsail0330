"""在独立输出目录编译 ZW810E 算子。仅允许使用空闲的单张 PPU。"""

import fcntl
import os
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


def check_idle(card):
    status = subprocess.check_output(["ppu-smi", "-i", str(card)], text=True, timeout=10)
    memory = re.search(r"(\d+)MiB\s*/\s*\d+MiB\s*\|\s*(\d+)%", status)
    if not (
        "No running processes found" in status
        and memory
        and int(memory[1]) <= 80
        and int(memory[2]) == 0
    ):
        raise RuntimeError(f"PPU {card} 正在使用或无法确认空闲，取消启动\n{status}")


@contextmanager
def idle_card(card):
    # 仅协调使用相同文件锁的进程，不能替代集群调度器。
    with open(f"/tmp/ppu-{card}.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"PPU {card} 已被其他实验预留") from exc
        check_idle(card)
        time.sleep(0.5)
        check_idle(card)
        yield


def build(runtime, variant="fast4"):
    """分别编译首版、调优版和扫参内核，避免不同版本覆盖同一份动态库。"""
    if variant not in ("first4", "fast4", "sweep"):
        raise ValueError(variant)
    source = "sweep.cu" if variant == "sweep" else "decode.cu"
    flags = ["-DINT4_FIRST"] if variant == "first4" else []
    library = Path(runtime).resolve() / f"{variant}.so"
    subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            *flags,
            str(Path(__file__).resolve().with_name(source)),
            "-o",
            str(library),
        ],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    return str(library)


def check_owner(card, service_pid):
    """vLLM 和 EngineCore 位于本次新建的进程组。遇到其他任务时只退出自己的服务。"""
    status = subprocess.check_output(["ppu-smi", "-i", str(card)], text=True, timeout=10)
    for pid in re.findall(rf"\|\s+{card}\s+N/A\s+N/A\s+(\d+)\s+", status):
        try:
            group = os.getpgid(int(pid))
        except ProcessLookupError:
            continue
        if group != service_pid:
            raise RuntimeError(f"PPU {card} 出现其他任务 PID {pid}，停止本次实验")
