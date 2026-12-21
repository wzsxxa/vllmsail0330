"""Select exactly one idle PPU. Refuse to measure a shared card."""
import os
import subprocess
import sys
import time

import torch
import triton


def index():
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not value.isdecimal():
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one free physical PPU index")
    return value


def smi(*args):
    return subprocess.check_output(
        ["ppu-smi", "-i", index(), *args, "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    ).strip()


def check(own=True):
    pids = set(smi("--query-compute-apps=pid").split())
    allowed = {str(os.getpid())} if own else set()
    if pids != allowed:
        raise RuntimeError(f"PPU {index()} process list changed, refusing to benchmark")


def status():
    fields = "index,name,pci.bus_id,memory.used,utilization.ppu,temperature.ppu,clocks.mem,clocks.cu,power.draw"
    values = smi("--query-ppu=" + fields).split(", ")
    return dict(zip(fields.split(","), values, strict=True))


def start(seed):
    check(own=False)
    before = status()
    if int(before["memory.used"]) > 256 or int(before["utilization.ppu"]) != 0:
        raise RuntimeError("Not an idle card")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single visible device")
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.empty(1, device="cuda")
    props = torch.cuda.get_device_properties(0)
    for _ in range(3):
        try:
            check()
            break
        except RuntimeError:
            time.sleep(0.2)
    check()
    torch.manual_seed(seed)
    return dict(before=before, torch=torch.__version__, triton=triton.__version__,
                python=sys.version.split()[0], sm_count=props.multi_processor_count,
                seed=seed, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def elapsed(fn, count):
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    ev[0].record()
    for _ in range(count):
        fn()
    ev[1].record()
    ev[1].synchronize()
    return ev[0].elapsed_time(ev[1]) / count
