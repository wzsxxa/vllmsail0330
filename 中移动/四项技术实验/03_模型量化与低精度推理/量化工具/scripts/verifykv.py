"""Holdout check on a different layer and sequence, and mixed sequence lengths."""
import torch,json,os,statistics as st
from pathlib import Path
from browsekv import make,had,book,store,decode,rel,timing
from fastkv import fast
torch.cuda.set_stream(torch.cuda.Stream())
torch.backends.cuda.matmul.allow_tf32=False
base=Path(os.environ['Z'])/'raw'
def read(i,j):
    return [x.cuda() for x in torch.load(base/f"{i}-{j}-a.pt",weights_only=True)]
def check(n,p,l,i,a,bench=False):
    old,new=make(a,n,p);ref=old(32).float()
    out=new(64,4,1,32).float()
    e=float(rel(ref,out))
    assert torch.isfinite(out).all() and e<.007,(n,p,e)
    res=dict(n=n,p=p,layer=l,id=i,rel=e)
    if bench:
        for name,fn in [('stock',lambda:old(64)),('paired',lambda:new(64,4,1,32))]:
            ts=timing(fn,loops=50);res[name]=st.median(ts);res[name+'_samples']=ts
    print(json.dumps(res),file=f,flush=True)
with open("results/fastverify.jsonl","x") as f:
    for j in [5,6,7]:
        for i in [3,31,55,63]:
            data=read(j,i)
            for p in [64,3072]:
                for n in [1,63,64,65,128,512,2048,3071,3072,3073,4096]:
                    check(n,p,i,j,data,p==3072 and n in [128,512,2048,4096])
            print(j,i,flush=True)
    for b in [2,3,4,5,8,12,16]:
        p=3072;n=4096
        lens=[1,4096,37,3072,3073,65,512,2000,2851,440,1703,925,773,1055,2080,3055][:b]
        q,k,v=read(6,55);query=torch.stack([q[m-1] for m in lens])
        r=had(seed=1222);c=book();mid=(c[:-1]+c[1:])/2
        sign=(r[:,0]*16).contiguous()
        tab=torch.arange(b*2,device='cuda',dtype=torch.int32).flip(0).view(b,2)
        cache=torch.full((2*b,p,4,262),91,dtype=torch.uint8,device="cuda")
        lengths=torch.tensor(lens,dtype=torch.int32,device='cuda')
        for row,m in enumerate(lens):
            j=torch.arange(m,device='cuda',dtype=torch.int32)
            slot=tab[row,j//p]*p+j%p
            shift=row*113
            store(k.roll(shift,0)[:m],v.roll(shift,0)[:m],cache,slot,r,mid,4,130,4)
        def orig():return decode(query,cache,tab,lengths,r.T,c,1/16,4,130,4,norm_correction=True,PiT=r,max_num_kv_splits=32)
        def mine():return fast(query,cache,tab,lengths,sign,c,32 if b<=4 else 16,4,1,32)
        ref=orig().float().clone();x=mine().float()
        errs=[float(rel(ref[i],x[i])) for i in range(b)]
        assert max(errs)<.007 and torch.isfinite(x).all(),errs
        res=dict(b=b,lens=lens,errors=errs)
        for name,fn in [('stock',orig),('paired',mine)]:
            ts=timing(fn,loops=20);res[name]=st.median(ts);res[name+'_samples']=ts
        print(json.dumps(res),file=f,flush=True)
        print(b,max(errs),flush=True)
