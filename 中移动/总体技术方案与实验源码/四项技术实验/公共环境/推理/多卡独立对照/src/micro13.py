"""CUDA graph collectives and real changing data validation. All data stay on a single host."""
import time,sys,json,os,math,statistics
from pathlib import Path
from datetime import timedelta
import torch,torch.distributed as dist
from peer13 import Direct
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
dev=torch.device('cuda',rank);torch.cuda.set_device(dev);torch.set_num_threads(1)
dist.init_process_group('nccl',device_id=dev,timeout=timedelta(seconds=120))
cpu=dist.new_group(backend='gloo',timeout=timedelta(seconds=120))
root=Path('raw/micro13');root.mkdir(parents=True,exist_ok=True)
path=root/(sys.argv[1]+f'_r{rank}.jsonl')
peers=Direct(cpu);peers.simple()
stream=torch.cuda.Stream(device=dev)
def trial(n,f):
    s=(n,5120)
    a=torch.randn((world,*s),device=dev,dtype=torch.bfloat16)
    x=a[rank].clone(); y=x.clone(); y2=x.clone()
    def check(x):
        ref=torch.zeros_like(x,dtype=torch.float32)
        for j in range(world):ref.add_(a[j])
        return (x!=ref.bfloat16()).sum().item()
    bad=native=0
    for _ in range(6):
        a.normal_();x.copy_(a[rank]);y2.copy_(x)
        dist.all_reduce(y2);peers.call(x,y)
        bad+=check(y);native+=check(y2)
    assert bad==0,(n,bad,rank)
    loops=48 if n<=32 else 16
    def ref():y2.copy_(x);dist.all_reduce(y2)
    def fast():peers.call(x,y)
    def record(fn):
        for _ in range(4):fn()
        peers.barrier();g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            for _ in range(loops):fn()
        peers.barrier();g.replay()
        return g
    b=record(ref);t=record(fast)
    stats={'base':[],'direct':[]}
    groups=[('base',b),('direct',t)]
    e1=torch.cuda.Event(enable_timing=True);e2=torch.cuda.Event(enable_timing=True)
    for rep in range(11):
        a.normal_();x.copy_(a[rank])
        for key,g in groups[::1 if rep%2==0 else -1]:
            peers.barrier()
            e1.record(); g.replay(); e2.record();e2.synchronize()
            stats[key].append(e1.elapsed_time(e2)*1000/loops)
        bad+=check(y);native+=check(y2)
    assert not bad and not peers.status(),(n,bad,rank)
    rec=dict(cards=os.environ['CUDA_VISIBLE_DEVICES'],world=world,rank=rank,rows=n,seed=67891,ops=loops,checked=17,
             elements=17*n*5120,base_mismatch=native,mismatch=bad,**stats)
    print(json.dumps(rec),file=f)
    if rank==0:print(n,round(statistics.median(stats['base']),2),round(statistics.median(stats['direct']),2),bad,flush=True)
with torch.no_grad(),torch.cuda.stream(stream),path.open('x',buffering=1)as f:
    torch.manual_seed(67891)
    for n in [1,2,4,8,12,16,24,32,48,64,96,128,192]:trial(n,f)
peers.close();dist.destroy_process_group()
