import torch
from gemv import launch
import json

torch.manual_seed(4242)
for n,k in [(5120,6144),(16384,5120)]:
    for spec in ([(2,512,2),(1,1024,8)] if k==6144 else [None]):
        count=0
        max_abs=0
        for _ in range(8):
            w=torch.randn((n,k),device='cuda',dtype=torch.bfloat16)
            if spec is None:
                b=torch.randn((96,k),device='cuda',dtype=w.dtype)
                wb=torch.cat([w,b])
            for i in range(16):
                x=torch.randn((1,k),device='cuda',dtype=w.dtype)
                ref=x@w.T
                if spec:
                    y=torch.empty_like(ref)
                    launch(x,w,y,spec)
                else:
                    ref=torch.cat([ref,x@b.T],dim=-1)
                    y=x@wb.T
                count+=(ref!=y).sum().item()
                max_abs=max(max_abs,(ref-y).abs().max().item())
        print(json.dumps(dict(n=n,k=k,spec=spec,diff=count,max_abs=max_abs,total=128*ref.numel())))
