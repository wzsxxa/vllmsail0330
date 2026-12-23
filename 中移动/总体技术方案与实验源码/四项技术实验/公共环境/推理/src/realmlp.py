"""Actual BF16 MLP of the first decoder layer on local ZW PPUs, with four independent inputs.
Compare the effect of communication scheduling and compute batching, including a dense numerical reference.
"""
from pathlib import Path
from time import perf_counter as now
from safetensors import safe_open
import torch,torch.distributed as dist,torch.nn.functional as F
import sys,math,json,os,time,datetime,random,statistics as st
r=int(os.environ['LOCAL_RANK']);n=int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(r);torch.set_num_threads(2)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=210),device_id=torch.device('cuda',r))
out=Path('raw/mlp');out.mkdir(exist_ok=True)
code=sys.argv[1]
f=(out/(code+f'_r{r}.jsonl')).open('x',buffering=1)
device='cuda';dtype=torch.bfloat16
def read(item):
    d=Path(os.environ['HYBRID']);idx=json.loads((d/'model.safetensors.index.json').read_text())
    key='model.language_model.layers.0.mlp.'+item+'_proj.weight'
    if key not in idx['weight_map']:key=next(k for k in idx['weight_map']if k.endswith('.layers.0.mlp.'+item+'_proj.weight')and 'visual'not in k and 'mtp'not in k)
    with safe_open(d/idx['weight_map'][key],framework='pt')as sf:
        return sf.get_tensor(key).to(device)
gate=read('gate');up=read('up');down=read('down')
assert gate.size()==up.size()and gate.shape[::-1]==down.shape and gate.shape[0]%n==0
gu=torch.cat([gate.chunk(n,0)[r],up.chunk(n,0)[r]],dim=0).contiguous()
dw=down.chunk(n,1)[r].contiguous()
base=torch.cat([gate,up],dim=0)
def mlp(x,w1,w2,y):
    left,right=F.linear(x,w1).chunk(2,-1)
    torch.mm(F.silu(left)*right,w2.t(),out=y)
def measure(m):
    count=4;k=gate.size(1)
    torch.manual_seed(1900+m)
    x=torch.randn(count*m,k,dtype=dtype,device=device)
    dist.broadcast(x,src=0)
    y=torch.empty_like(x);ref=torch.empty_like(x)
    mlp(x,base,down,ref)
    xs=x.chunk(count);ys=y.chunk(count)
    def serial():
        for a,b in zip(xs,ys):
            mlp(a,gu,dw,b)
            dist.all_reduce(b)
    def async_group():
        calls=[]
        for a,b in zip(xs,ys):
            mlp(a,gu,dw,b);calls.append(dist.all_reduce(b,async_op=True))
        for w in calls:w.wait()
    def packed():
        for a,b in zip(xs,ys):mlp(a,gu,dw,b)
        dist.all_reduce(y)
    def two():
        calls=[]
        for a,b in zip(x.chunk(2,0),y.chunk(2,0)):
            mlp(a,gu,dw,b);calls.append(dist.all_reduce(b,async_op=True))
        for w in calls:w.wait()
    def all_in():
        mlp(x,gu,dw,y);dist.all_reduce(y)
    choices={'serial':serial,'overlap':async_group,'reduce_once':packed,'two_packs':two,'full':all_in}
    loops=8 if m<=128 else 4
    reference=None;results=[]
    for label,op in choices.items():
        op();torch.cuda.synchronize()
        if reference is None:reference=y.clone()
        diff=y.float()-ref.float()
        rel=(diff.norm()/ref.float().norm()).item();absmax=diff.abs().max().item()
        same=bool(torch.equal(y,reference))
        assert math.isfinite(rel)
        gap=(y.float()-reference.float()).norm()/reference.float().norm()
        mismatch=int((y!=reference).sum().item())
        flag=torch.tensor([int(same),int(rel<.03),int(gap<.03)],device=device,dtype=torch.int32)
        dist.all_reduce(flag,op=dist.ReduceOp.MIN)
        assert flag[1:].min().item()==1
        print(code,r,m,label,rel,same,mismatch,gap.item(),flush=True)
        for _ in range(4):op()
        results.append(dict(data=code,devices=os.environ['CUDA_VISIBLE_DEVICES'],rank=r,size=n,rows=m,chunks=count,shape=list(gate.shape),loop=loops,path=label,rel=rel,maxabs=absmax,same=same,mismatch=mismatch,relative_to_serial=gap.item(),host=[],event=[]))
    for j in range(9):
        for i in [(u+j)%len(choices)for u in range(len(choices))]:
            item=results[i];op=choices[item['path']]
            torch.cuda.synchronize();dist.barrier();torch.cuda.synchronize()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            t=now();a.record()
            for _ in range(loops):op()
            b.record();b.synchronize()
            item['host'].append((now()-t)*1e6/loops);item['event'].append(a.elapsed_time(b)*1000/loops)
    for item in results:print(json.dumps(item),file=f)
    if r==0:print(code,m,[round(st.median(item['event']),3)for item in results],flush=True)
try:
    for m in [1,4,8,16,32,64,128,256,512,1024]:measure(m)
finally:
    f.close();dist.destroy_process_group()
