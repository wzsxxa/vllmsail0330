"""TP-local peer buffers allocated outside model weights. All ranks use an identical ordered stream."""
import os,ctypes as c,json,sys,time,math
from pathlib import Path
import torch,torch.distributed as dist

def check(ret):
    if ret: raise RuntimeError('peer kernel returned '+str(ret))
class Direct:
    def __init__(self,cpu_group,library=None):
        self.group=cpu_group
        self.n=dist.get_world_size(cpu_group);self.rank=dist.get_rank(cpu_group)
        lib=c.CDLL(library or os.getenv('MP13_LIB',str(Path(__file__).resolve().parents[1]/'cache'/'libdirect.so')))
        self.lib=lib;self.h=c.c_void_p();b=c.create_string_buffer(64)
        check(lib.allocate(c.byref(self.h),self.rank,self.n,b))
        handles=[None]*self.n
        dist.all_gather_object(handles,b.raw,group=cpu_group)
        for i,h in enumerate(handles):
            if self.rank!=i:check(lib.linkpeer(self.h,i,c.create_string_buffer(h)))
        dist.barrier(group=cpu_group)
        self.device=torch.cuda.current_device()
    def call(self,x,y):
        check(self.lib.reduce(self.h,c.c_void_p(x.data_ptr()),c.c_void_p(y.data_ptr()),x.numel(),c.c_void_p(torch.cuda.current_stream().cuda_stream)))
        return y
    def barrier(self):
        torch.cuda.synchronize();dist.barrier(group=self.group)
    def status(self):
        val=c.c_uint();check(self.lib.query(self.h,c.byref(val)));return val.value
    def close(self):
        self.barrier();check(self.lib.clean(self.h,0));dist.barrier(group=self.group);check(self.lib.clean(self.h,1))
    def simple(self):
        x=torch.full((1,5120),self.rank+1,dtype=torch.bfloat16,device='cuda')
        y=torch.empty_like(x); self.barrier()
        self.call(x,y)
        assert torch.all(y==(self.n*(self.n+1)//2)).item() and self.status()==0
        self.barrier()
if __name__=='__main__':
    from datetime import timedelta
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1)
    dist.init_process_group('gloo',timeout=timedelta(seconds=60))
    e=Direct(dist.group.WORLD)
    print('mapped',e.rank,flush=True); e.simple();print('passed',e.rank,flush=True);e.close()
    dist.destroy_process_group()
