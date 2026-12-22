"""Exercise tiny spans and exact centroid ties, no valid user data."""
import torch,json
from paged import book,had,store
from writekv import write
r=had(seed=1222);s=(r[:,0]*16).contiguous();c=book()
t=(c[:-1]+c[1:])/2
u=torch.arange(256,device='cuda').float()
out=[]
for label,vec in [('zero',u*0),('constant',u*0+1.25),('tiny',u*1.e-9),('bipolar',u/255*2-1),('shifted',8+u/255)]:
    val=vec.bfloat16()[None,None,:].expand(1,4,256).contiguous();key=torch.zeros_like(val)
    slot=torch.tensor([0],device='cuda',dtype=torch.int64)
    a=torch.zeros((1,128,4,262),device='cuda',dtype=torch.uint8);b=a.clone()
    store(key,val,a,slot,r,t,4,130,4)
    write(key,val,b,slot,s,t)
    assert torch.equal(a,b)
    code=a[0,0,0]
    v=code[130:258].int()
    x=torch.stack([v&15,v>>4],-1).flatten().float()
    sc,lo=code[258:].view(torch.float16).float().tolist()
    error=(sc*x+lo-val[0,0].float()).abs()
    out.append(dict(label=label,same=True,k0=int(code[0]),klen=float(code[128:130].view(torch.float16)[0]),scale=sc,lo=lo,used=int(x.unique().numel()),absmax=float(error.max())))
    z=val[0,0].float()
    safe=((z.max()-z.min())/15).clamp(min=2**-24).half().float()
    fixed=((z-z.min())/safe+0.5).floor().clamp(0,15)*safe+z.min().half().float()
    out[-1].update(alternate_scale=float(safe),alternate_error=float((fixed-z).abs().max()))
    print(label,out[-1],flush=True)
open('results/value_edges.json','x').write(json.dumps(out,indent=1))
