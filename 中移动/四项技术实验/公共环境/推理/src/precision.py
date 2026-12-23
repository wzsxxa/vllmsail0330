"""Run a controlled collective-only input through five aggregation policies.
Measure both agreement across ranks and agreement to a fixed-order FP32 reference, before BF16 rounding.
"""
import os,sys,json,torch,time,statistics as st,torch.distributed as dist,datetime,math
from pathlib import Path
r=int(os.environ['LOCAL_RANK']);n=int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(r);dev='cuda'
dist.init_process_group('nccl',device_id=torch.device('cuda',r),timeout=datetime.timedelta(seconds=180))
out=Path('raw/mlp');out.mkdir(exist_ok=True)
tag=sys.argv[1]
def stats(a,b):
    x=a.float()-b.float()
    return [int((a!=b).sum().item()),float(x.norm()/b.float().norm()),float(x.abs().max())]
def series(m,i):
    torch.manual_seed(39288+11*r+15*i+m)
    x=torch.randn((4*m,5120),dtype=torch.bfloat16,device=dev)
    # A fixed summation order is imposed for the reference; it never enters the timed window.
    truth=torch.zeros_like(x,dtype=torch.float32)
    for src in range(n):
        z=x.clone();dist.broadcast(z,src=src);truth+=z.float()
    def operate(mode):
        y=x.clone()
        if mode=='b16_serial':
            for z in y.chunk(4):dist.all_reduce(z)
        elif mode=='b16_full':dist.all_reduce(y)
        elif mode=='b16_owner':
            dist.reduce(y,0)
            dist.broadcast(y,0)
        elif mode=='f32_full':
            y=y.float();dist.all_reduce(y);y=y.bfloat16()
        elif mode=='f32_serial':
            y=y.float()
            for z in y.chunk(4):dist.all_reduce(z)
            y=y.bfloat16()
        else:raise ValueError
        return y
    choices=['b16_serial','b16_full','b16_owner','f32_full','f32_serial']
    serial=operate(choices[0])
    vals=[]
    for j,mode in enumerate(choices):
        y=operate(mode);peer=y.clone()
        dist.broadcast(peer,0)
        d=dict(m=m,rep=i,rank=r,n=n,mode=mode,elems=x.numel(),across=stats(y,peer),serial=stats(y,serial),
               error=stats(y,truth),rounded=stats(y,truth.bfloat16()),times=[])
        vals.append(d)
    for j in range(5):
        for item in (vals[j:]+vals[:j]):
            mode=item['mode'];loops=5 if m<=128 else 2
            torch.cuda.synchronize();dist.barrier();torch.cuda.synchronize()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(loops):y=operate(mode)
            b.record();b.synchronize();item['times'].append(1000*a.elapsed_time(b)/loops)
    return vals
try:
    with (out/(tag+f'_r{r}.jsonl')).open('x',buffering=1)as f:
        for m in [1,2,4,8,16,24,32,64,128,256,512,1024]:
            for i in range(4):
                for row in series(m,i):print(json.dumps(row),file=f)
            if not r:print(tag,m,flush=True)
finally:dist.destroy_process_group()
