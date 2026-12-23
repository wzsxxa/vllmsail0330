"""Compare the two physical layouts for one logical AoS page, including the rounded tail."""
import torch,math,os,json
from paged import store,decode,had,book,read
torch.cuda.set_stream(torch.cuda.Stream())
torch.backends.cuda.matmul.allow_tf32=False
p=8192;step=p*4096
r=had(seed=1222);c=book();mid=(c[1:]+c[:-1])/2
q,k,v=read(47)
k=k.repeat(3,1,1);v=v.repeat(3,1,1)
blocks=torch.tensor([[2,0]],device='cuda',dtype=torch.int32)
with open("results/padding.jsonl","x") as f:
    for n in [1,64,127,128,129,4608,8191,8192,8193,12288]:
        x=torch.arange(n,device='cuda',dtype=torch.int32)
        slot=blocks[0,x//p]*p+x%p
        b=torch.full((3,step),91,device='cuda',dtype=torch.uint8)
        padded=b[:,:1048*p].view(3,p,4,262)
        plain=padded.contiguous()
        def stepfn(cache):
            store(k[:n],v[:n],cache,slot,r,mid,4,130,4)
            return decode(q[-1:],cache,blocks,torch.tensor([n],device='cuda',dtype=torch.int32),r.T,c,1/16,4,130,4,norm_correction=True,PiT=r,max_num_kv_splits=32).clone()
        a=stepfn(padded);ans=stepfn(plain)
        same=bool(torch.equal(padded,plain));unchanged=bool((b[:,1048*p:]==91).all() and (b[1]==91).all())
        equal=bool(torch.equal(a,ans))
        print(json.dumps(dict(p=p,n=n,stride=padded.stride(0),coded_equal=same,guard=unchanged,output_equal=equal)),file=f,flush=True)
        assert same and unchanged and equal
