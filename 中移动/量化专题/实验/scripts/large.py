"""Long-prefill tile measurements, identical encoded input under all integer variants."""
import torch,triton,statistics as st,json,sys
from micro import SHAPES
import lowbit,intmm,adaptive
torch.manual_seed(7819);torch.cuda.set_stream(torch.cuda.Stream())
torch.backends.cuda.matmul.allow_tf32=False
def mm(x,z,s,inv,config):
    m,k=x.shape;n=z.shape[0]
    q=torch.empty_like(x,dtype=torch.int8)
    a=x.new_empty((m,),dtype=torch.float32)
    adaptive._prep[(m,)](x,inv,q,a,k,triton.next_power_of_2(k),num_warps=16)
    bm,bn,bk,w,stage=config
    y=x.new_empty((m,n))
    assert n%bn==0 and k%bk==0
    intmm._imm[(n//bn,triton.cdiv(m,bm))](q,z,a,s,y,m,n,k,bm,bn,bk,num_warps=w,num_stages=stage)
    return y
params=[(64,128,128,4,3),(64,128,64,4,3),(128,128,64,4,3),(128,128,64,8,3),(128,128,128,4,3),(128,128,128,8,3),(128,256,64,8,3),(128,256,128,8,2),(256,128,64,8,3),(256,128,128,8,2),(128,64,64,4,3),(128,64,128,4,3),(64,256,64,4,3)]
def test(n,k,m,f):
    w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*.01
    z,s=lowbit.encode(w,8,k)
    inv=torch.rand(k,device='cuda')+.5
    x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
    a=mm(x,z,s,inv,params[0])
    for tag in ['bf','w8']+params:
        def fn():
            if tag=='bf':return torch.nn.functional.linear(x,w)
            if tag=='w8':return lowbit.run(x,z,s,'sep')
            return mm(x,z,s,inv,tag)
        try:
            y=fn()
            same=None if isinstance(tag,str) else torch.equal(a,y)
            assert same!=False
            ts=lowbit.timing(fn,loops=2,repeats=5)
            print(json.dumps(dict(n=n,k=k,m=m,tag=tag,same=same,times=ts,us=st.median(ts))),file=f,flush=True)
            print(n,k,m,tag,round(st.median(ts),1),flush=True)
        except triton.runtime.errors.OutOfResources:
            print('OutOfResources',n,k,m,tag,flush=True)
if __name__=='__main__':
    with open('results/large.jsonl','x') as f:
        for m in (4608,2048):
            for n,k in SHAPES:test(n,k,m,f)
