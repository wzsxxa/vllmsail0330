"""Collective and dependent/independent work, with a per-rank device clock and a synchronized host clock."""
import os,sys,time,json,math,statistics as st,itertools,datetime
from pathlib import Path
import torch,torch.distributed as dist
rank=int(os.environ['LOCAL_RANK']);size=int(os.environ['WORLD_SIZE'])
torch.set_num_threads(1);torch.cuda.set_device(rank)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=155),device_id=torch.device('cuda',rank))
dev=torch.device('cuda',rank);dtype=torch.bfloat16
name=sys.argv[1];out=Path('raw/comm');out.mkdir(parents=True,exist_ok=True)
f=(out/f'{name}_r{rank}.jsonl').open('x',buffering=1)
def tensor(shape,z=None,d=dtype):
    return torch.full(shape,rank+1 if z is None else z,dtype=d,device=dev)
def sync():
    torch.cuda.synchronize();dist.barrier();torch.cuda.synchronize()
def bench(mode,n,elem,call,trial,validate,loops=32,**params):
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    sync();trial();torch.cuda.synchronize()
    ok=bool(validate());assert ok,(rank,mode,n)
    for _ in range(4):call()
    gpu=[];host=[]
    for rep in range(9):
        sync()
        t=time.perf_counter();a.record()
        for _ in range(loops):call()
        b.record();b.synchronize();host.append((time.perf_counter()-t)*1e6/loops)
        gpu.append(a.elapsed_time(b)*1000/loops)
    rec=dict(name=name,devices=os.environ['CUDA_VISIBLE_DEVICES'],size=size,rank=rank,mode=mode,n=n,bytes=elem*2,gpu=gpu,host=host,ok=ok,loops=loops,**params)
    print(json.dumps(rec),file=f)
    if rank==0:print(name,mode,n,round(st.median(gpu),2),round(st.median(host),2),flush=True)
def basic(n):
    width=5120;L=width*n;loops=min(80,max(4,26214400//L))
    x=tensor((L,));y=tensor((L//size,));big=tensor((L,),0);short=tensor((L//size,),0)
    def ar():dist.all_reduce(x)
    def gather():dist.all_gather_into_tensor(big,y)
    def rs():dist.reduce_scatter_tensor(short,x)
    def bc():dist.broadcast(x,0)
    def expect(q,v):return torch.all(q==v).item()
    def one_ar():
        x.fill_(rank+1);ar()
    def one_rs():
        x.fill_(rank+1);rs()
    total=size*(size+1)//2
    def ar_check():
        ok=expect(x,total);x.zero_();return ok
    bench('allreduce',n,L,ar,one_ar,ar_check,loops)
    bench('allgather',n,L,gather,gather,lambda:all(expect(q,i+1)for i,q in enumerate(big.chunk(size))),loops)
    bench('reducescatter',n,L,rs,one_rs,lambda:expect(short,total),loops)
    x.fill_(rank+1)
    bench('broadcast',n,L,bc,bc,lambda:expect(x,1),loops)
    if size==2:
        def pp():
            if rank==0:
                dist.send(x,1);dist.recv(big,1)
            else:
                dist.recv(big,0);dist.send(big,0)
        bench('roundtrip',n,L,pp,pp,lambda:expect(big,1),max(4,loops//3))
def packed(n,parts):
    L=n*5120;total=size*(size+1)//2
    xs=[tensor((L,))for _ in range(parts)];buf=tensor((L*parts,))
    def sep():
        for x in xs:dist.all_reduce(x)
    def one():dist.all_reduce(buf)
    views=list(buf.chunk(parts))
    def copy():
        for u,v in zip(xs,views):v.copy_(u)
        dist.all_reduce(buf)
        for u,v in zip(xs,views):u.copy_(v)
    def reset():
        for v in xs+[buf]:v.fill_(rank+1)
    def validate(qs):
        ok=all(torch.all(q==total).item()for q in qs)
        for q in xs+[buf]:q.zero_()
        return ok
    for key,fn in [('separate',sep),('contiguous',one),('packcopy',copy)]:
        reset();bench(key,n,L*parts,fn,fn,lambda:validate([buf]if key=='contiguous'else xs),max(5,30//parts),parts=parts)
def overlap(n):
    # The two work items have no data dependency. The projection uses a distinct input tensor.
    L=n*5120;z=tensor((L,),0);x=tensor((n,5120),1/64);w=tensor((5120,2560),1/32);y=tensor((n,2560),0)
    def gemm():torch.mm(x,w,out=y)
    def reduction():dist.all_reduce(z)
    def blocking():reduction();gemm()
    def nonblocking():
        t=dist.all_reduce(z,async_op=True)
        gemm();t.wait()
    for k,call in [('gemm',gemm),('collective',reduction),('serial',blocking),('async',nonblocking)]:
        def trial():z.fill_(rank+1);y.zero_();call()
        def validate():
            ok=(k=='collective'or torch.all(y==2.5).item())and (k=='gemm'or torch.all(z==size*(size+1)//2).item())
            z.zero_();return ok
        bench(k,n,L,call,trial,validate,max(5,min(48,5000//n)))
try:
    for n in [1,2,4,8,16,32,64,128,256,512,1024,2048,4096]:basic(n)
    if '--basic'not in sys.argv:
        for n in [1,8,128,512]:
            for parts in [2,4,8]:packed(n,parts)
        for n in [1,8,64,128,512,1024,2048]:overlap(n)
    sync();f.close()
finally:dist.destroy_process_group()
