"""Test nvcc-built 128-bit BF16 load/FP32-reduction kernels on ZW810E."""
import ctypes
import json
from pathlib import Path
from statistics import median
import torch
from memory import timing

library = ctypes.CDLL(str(Path(__file__).parent / ".local/native.so"))
gemv = library.vector_kernel
gemv.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*6 + [ctypes.c_void_p]
gemv.restype = ctypes.c_int


def launch(x,w,y,spec):
    n,k = w.shape
    assert all(t.is_contiguous() and t.data_ptr()%16 == 0 and t.dtype==torch.bfloat16
               and t.device == x.device and t.is_cuda for t in (x,w,y))
    assert n == y.numel() and k == x.numel() and n*k < 2**31
    status = gemv(x.data_ptr(),w.data_ptr(),y.data_ptr(),n,k,*spec,
                  torch.cuda.current_stream().cuda_stream)
    if status != 0:
        raise RuntimeError(f"launch failed with code {status}")


def bench(n,k):
    x = torch.randn((1,k), dtype=torch.bfloat16, device="cuda")
    weights = torch.randn((8,n,k), dtype=x.dtype, device=x.device).unbind()
    y = torch.empty((1,n), dtype=x.dtype, device=x.device)
    ref = x @ weights[-1].T
    def measure(spec):
        def cycle():
            for w in weights:
                if spec:
                    launch(x,w,y,spec)
                else:
                    torch.mm(x,w.T,out=y)
        times = [t/8 for t in timing(cycle, repeats=5, loops=4)]
        err = ((ref.float()-y.float()).norm()/ref.float().norm()).item()
        assert err < .002, (spec,err)
        print(json.dumps(dict(n=n,k=k,kind="cpp" if spec else "mm",spec=spec or 0,
                              us=median(times),gb_s=n*k*.002/median(times),
                              rel_l2=err,diff=(ref!=y).sum().item(),times=times)),flush=True)
    for threads in (32,64,128):
        measure(None)
        for row in ((2,4,8) if threads==32 else (1,2,4)):
            for lanes in (2,8):
                for perm in (1,16,32,64,128,256):
                    if n%(perm*row)==0:
                        measure((threads,row,lanes,perm))
    measure(None)


if __name__ == "__main__":
    torch.manual_seed(207)
    torch.cuda.set_stream(torch.cuda.Stream())
    for shape in [(34816,5120),(5120,17408),(5120,6144)]:
        bench(*shape)
