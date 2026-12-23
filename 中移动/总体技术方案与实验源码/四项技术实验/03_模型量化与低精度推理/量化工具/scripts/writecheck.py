from writekv import write
from paged import *
from kv_eval import root
torch.cuda.set_stream(torch.cuda.Stream())
torch.backends.cuda.matmul.allow_tf32=False
r=had(seed=1222);s=(r[:,0]*16).contiguous();c=book();cut=(c[:-1]+c[1:])/2
def one(data,p,n,i,j):
    q,k,v=data
    b=math.ceil(n/p)
    table=torch.arange(2*b-1,0,-2,device='cuda',dtype=torch.int32)[None,:]
    ind=torch.arange(n,device='cuda',dtype=torch.int32)
    slot=table[0,ind//p]*p+ind%p
    lens=torch.tensor([n],device='cuda',dtype=torch.int32)
    a=torch.full((2*b,p,4,262),91,device='cuda',dtype=torch.uint8)
    z=a.clone()
    def bf():store(k[:n],v[:n],a,slot,r,cut,4,130,4)
    def fused():write(k[:n],v[:n],z,slot,s,cut)
    bf();fused()
    keep=z.clone();write(k[:1],v[:1],z,torch.full_like(slot[:1],-1),s,cut)
    assert torch.equal(z,keep)
    mask=torch.ones((2*b*p,),device='cuda',dtype=torch.bool);mask[slot.long()]=False
    assert (z.view(-1,4,262)[mask]==91).all()
    def att(x):return decode(q[n-1:n],x,table,lens,r.T,c,1/16,4,130,4,norm_correction=True,PiT=r,max_num_kv_splits=32)
    diff=(a!=z)
    rec=dict(n=n,p=p,i=i,j=j,guard=True,neg=True,kdiff=int(diff[:,:,:,:128].sum()),normdiff=int(diff[:,:,:,128:130].sum()),vdiff=int(diff[:,:,:,130:].sum()),rel=float(rel(att(a).float(),att(z).float())))
    assert rec['rel']<.03 and rec['vdiff']==0,rec
    if n in [1,128,512,2048,4096] and p==128:
        for name,fn in [('stock',bf),('fused',fused)]:
            ts=timing(fn,loops=50);rec[name]=st.median(ts);rec[name+'_samples']=ts
    print(json.dumps(rec),file=log,flush=True)
with open('results/writecheck.jsonl','x') as log:
    for i in [3,31,47,55,63]:
        for j in [4,5,6,7]:
            data=[t.cuda() for t in torch.load(root/f'{j}-{i}-a.pt',weights_only=True)]
            for p in [128,3072]:
                for n in [1,127,128,129,512,2048,3071,3072,3073,4096]:one(data,p,n,i,j)
            print(i,j,flush=True)
