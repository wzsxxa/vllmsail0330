"""Tile sweep. Every trial checked against the stock decoder before timing."""
from fastkv import fast
from paged import had,book,read,store,decode,timing,rel
import torch,json,statistics as st,math
def make(data,n,p=3072):
    q,k,v=data
    q=q[n-1:n];k=k[:n];v=v[:n]
    r=had(seed=1222);c=book();mid=(c[:-1]+c[1:])/2
    sign=(r[:,0]*16).contiguous()
    np=math.ceil(n/p)
    blocks=torch.arange(2*np-1,0,-2,device="cuda",dtype=torch.int32).view(1,-1)
    pos=torch.arange(n,device="cuda",dtype=torch.int32)
    slots=(blocks[0,pos//p]*p+pos%p).contiguous()
    cache=torch.full((2*np,p,4,262),91,device='cuda',dtype=torch.uint8)
    seq=torch.tensor([n],device='cuda',dtype=torch.int32)
    store(k,v,cache,slots,r,mid,4,130,4)
    def old(splits=32):
        return decode(q,cache,blocks,seq,r.T,c,1/16,4,130,4,norm_correction=True,PiT=r,max_num_kv_splits=splits)
    def new(*args):
        return fast(q,cache,blocks,seq,sign,c,*args)
    return old,new
if __name__=='__main__':
    torch.cuda.set_stream(torch.cuda.Stream());torch.backends.cuda.matmul.allow_tf32=False
    d=read(47)
    with open('results/fastgrid.jsonl','x') as f:
        for n in [128,512,2048,4096]:
            old,new=make(d,n);ref=old().float()
            def rec(fn,tag,args):
                ff=lambda:fn(*args)
                t=ff().float();e=rel(ref,t).item()
                assert torch.isfinite(t).all() and e<.006,(n,args,e)
                ts=timing(ff,loops=50)
                print(json.dumps(dict(n=n,tag=tag,args=args,rel=e,us=st.median(ts),times=ts)),file=f,flush=True)
            for s in (8,16,32,64,128):
                rec(old,'stock',[s])
                for k,w in [(4,1),(8,1),(8,2),(16,2),(16,4)]:
                    for j in [32,64]:rec(new,'paired',[s,k,w,j])
                print(n,s,flush=True)
