"""Replay a mixed-size stream without a host barrier between contractions.
Compare every retained output to an ordered FP32 sum, then BF16 rounding.
Run on one host and on idle, independently allocated cards only.
"""
import sys,os,hashlib,json,random,platform
from pathlib import Path
from datetime import timedelta
import torch,torch.distributed as dist
from peer13 import Direct
tag=sys.argv[1]
size=int(sys.argv[2])
assert size in (4,8,12,16,24,32,48,64,96,128,192)
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(rank);torch.set_num_threads(1)
dist.init_process_group('gloo',timeout=timedelta(seconds=180))
lib=Direct(dist.group.WORLD);lib.simple()
cut=int(os.environ.get('MP13_CUT',0))
direct=Direct(dist.group.WORLD,str(Path(__file__).resolve().parents[1]/'cache'/'libdirect.so')) if cut else None
if direct:direct.simple()
seed=2793
rng=random.Random(seed)
sizes=[1,size,1,2,1,3,2,size,max(1,size-1),size]+[rng.randint(1,size) for _ in range(38)]
libpath=Path(lib.lib._name)
path=Path('raw/changes13');path.mkdir(exist_ok=True)
p=path/(tag+f'_r{rank}.json')
assert not p.exists()
s=torch.cuda.Stream()
with torch.no_grad(), torch.cuda.stream(s):
    torch.manual_seed(seed)
    x=[torch.empty((n,5120),device='cuda',dtype=torch.bfloat16) for n in sizes]
    y=[torch.empty_like(t)for t in x]
    ref=[torch.empty_like(t)for t in x]
    def prepare(i):
        for j,n in enumerate(sizes):
            v=torch.randn((world,n,5120),device='cuda',dtype=torch.bfloat16)
            if (i+j)%3==0: v[1].copy_(-v[0])
            if (i+j)%3==1: v[0].mul_(128.)
            x[j].copy_(v[rank])
            tmp=torch.zeros((n,5120),device='cuda',dtype=torch.float32)
            for z in v:tmp.add_(z)
            ref[j].copy_(tmp)
    def execute():
        for u,v in zip(x,y):(direct if u.shape[0]<=cut else lib).call(u,v)
    prepare(-1);lib.barrier();execute();lib.barrier()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=s):execute()
    lib.barrier()
    results=[]
    for k in range(24):
        prepare(k)
        if k%3:graph.replay()
        else:execute()
        errs=torch.stack([(u!=v).sum()for u,v in zip(y,ref)]).tolist()
        results.append(dict(mode='replay'if k%3 else'eager',step=k,mismatches=errs))
        assert sum(errs)==0,(k,rank,errs)
    assert lib.status()==0
    if direct:assert direct.status()==0
    doc=dict(cut=cut,secondary=None if not cut else hashlib.sha256(Path(direct.lib._name).read_bytes()).hexdigest(),devices=os.environ['CUDA_VISIBLE_DEVICES'],rank=rank,seed=seed,library=libpath.name,
             sha256=hashlib.sha256(libpath.read_bytes()).hexdigest(),sizes=sizes,trials=results,width=5120,
             elements=24*sum(sizes)*5120)
    p.write_text(json.dumps(doc,separators=(',',':'))+'\n')
    print(tag,rank,doc['elements'],flush=True)
if direct:direct.close()
lib.close();dist.destroy_process_group()
