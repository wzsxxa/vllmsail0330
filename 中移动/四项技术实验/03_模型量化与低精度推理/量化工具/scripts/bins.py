"""Empirical cell occupancy, fixed-range uniform vs Lloyd, constant-vector boundaries."""
from kv_eval import torch,had,book,root,json
import math
torch.backends.cuda.matmul.allow_tf32=False
r=had(seed=1222);h=had();c=book()
with open("results/bins.jsonl","x") as f:
    for i in range(3,64,4):
        for j in range(4,8):
            a=torch.load(root/f'{j}-{i}-a.pt',weights_only=True)[1].cuda().float()
            for tr,x in [('raw',a),('had',a@h),('rht',a@r)]:
                z=x/x.norm(dim=-1,keepdim=True).clamp(min=1.e-8)
                for name,pts in [('lm',c),('fixed',torch.linspace(-c[-1].item(),c[-1].item(),16,device='cuda'))]:
                    q=torch.bucketize(z,(pts[:-1]+pts[1:])*.5)
                    count=torch.bincount(q.flatten(),minlength=16)
                    den=z.square().mean()
                    d=(pts[q]-z).square()
                    nratio=pts[q].norm(dim=-1)
                    print(json.dumps(dict(layer=i,id=j,tr=tr,mode=name,count=count.cpu().tolist(),
                       mse=float(d.mean()),tail=float((z.abs()>pts[-1]).float().mean()),
                       pow4=float(z.pow(4).mean()/den.square()),low=float((nratio<.98).float().mean()),
                       high=float((nratio>1.02).float().mean()),rmin=float(nratio.min()),rmax=float(nratio.max()),
                       raterr=float((nratio-1).abs().mean()))),file=f,flush=True)
        print(i,flush=True)
