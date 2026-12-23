"""Controlled, bounded rank delay: one job, no external traffic or changes to hardware."""
from pathlib import Path
from time import perf_counter as clock
import torch,torch.distributed as dist,sys,json,os,time,datetime,statistics as st
r=int(os.environ['LOCAL_RANK']);n=int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(r);torch.set_num_threads(2)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=155),device_id=torch.device('cuda',r))
out=Path('raw/mlp');out.mkdir(exist_ok=True)
x=torch.empty(5120*8,dtype=torch.bfloat16,device='cuda')
fname=out/(sys.argv[1]+f'_r{r}.jsonl')
def event(target,pause,i):
    x.fill_(r+1)
    torch.cuda.synchronize();dist.barrier();torch.cuda.synchronize()
    start=clock()
    if target==r:time.sleep(pause/1000)
    enter=clock();dist.all_reduce(x);torch.cuda.synchronize();end=clock()
    assert bool((x==n*(n+1)//2).all())
    return dict(target=target,pause=pause,rep=i,rank=r,size=n,start=start,enter=enter,end=end,work=1000*(enter-start),comm=1000*(end-enter))
try:
    with fname.open('x',buffering=1)as f:
        for i in range(10):event(-1,0,-1)
        for ms in [0,1,5,15]:
            for i in range(20):
                obj=event(i%n if ms else -1,ms,i)
                print(json.dumps(obj),file=f)
finally:dist.destroy_process_group()
