"""Opt in to the TP group only. Full model weights and attention kernels remain unchanged."""
import hashlib,json,os,time,torch
import torch.distributed as dist
from pathlib import Path
from collections import Counter
from vllm.v1.worker.gpu_worker import Worker
from peer13 import Direct

class Worker13(Worker):
    def init_device(self):
        result=super().init_device()
        from vllm.distributed.parallel_state import get_tp_group
        tp=get_tp_group(); cpu_group=tp.cpu_group;comm=tp.device_communicator
        from vllm.distributed.parallel_state import in_the_same_node_as
        if not all(in_the_same_node_as(cpu_group,0)):raise RuntimeError('only one local node supported')
        path=Path(os.environ['PROJ3_DATA'])/f'peer_{self.rank}.json'
        limit=int(os.environ['MP13_ROWS']);assert 0<limit<=192
        engine=Direct(cpu_group);engine.simple()
        cut=int(os.environ.get('MP13_CUT',0));assert 0<=cut<limit
        small=None
        if cut:
            small=Direct(cpu_group,str(Path(__file__).resolve().parents[1]/'cache'/'libdirect.so'))
            small.simple()
        orig=comm.all_reduce;seen=Counter()
        def reduce(x):
            use=(x.is_cuda and x.is_contiguous() and x.dtype==torch.bfloat16 and
                 x.ndim==2 and x.shape[1]==5120 and 0<x.shape[0]<=limit and
                 x.data_ptr()%4==0 and x.device.index==engine.device)
            seen[(str(tuple(x.shape)),bool(torch.cuda.is_current_stream_capturing()),use)]+=1
            if not use:return orig(x)
            return (small if x.shape[0]<=cut else engine).call(x,torch.empty_like(x))
        self.mp13engine=engine
        comm.all_reduce=reduce
        def record():
            lib=Path(engine.lib._name)
            doc=dict(cut=cut,secondary=None if small is None else hashlib.sha256(Path(small.lib._name).read_bytes()).hexdigest(),library=lib.name,sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),limit=limit,rank=engine.rank,size=engine.n,device=engine.device,
                     observations=[dict(shape=k[0],graph=k[1],direct=k[2],calls=n)for k,n in seen.items()],
                     error=engine.status() or (small.status()if small else 0))
            path.write_text(json.dumps(doc,indent=1))
        self.write13=record;record();return result
    def compile_or_warm_up_model(self,*args,**kwargs):
        result=super().compile_or_warm_up_model(*args,**kwargs)
        torch.cuda.synchronize();self.write13()
        return result
