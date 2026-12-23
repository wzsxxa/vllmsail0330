"""Select activation groups on the original calibration split, only for the 55 GEMMs in fallback."""
import torch,os,json
from smooth import w,calibrate,scale,parts
import lowbit,adaptive
def fit(i,name,f):
    xw=torch.cat([w(i,part)for part in parts(i)[name]]).float()
    a,x=calibrate(i,name,True)
    target=x@xw.T
    n,k=xw.shape
    for alpha in (0,.25,.4,.5,.6,.75):
        s=scale(a,xw,alpha);u=x*s.reciprocal()
        zz,c=lowbit.encode(xw*s,8,k)
        z=zz.float()
        def err(y,span):return float((y[span]-target[span]).norm()/target[span].norm())
        v=u.bfloat16().float()@z.T*c.T.float()
        base=dict(i=i,name=name,alpha=alpha,fit16=err(v,slice(0,128)),eval16=err(v,slice(128,None)))
        for ng in (1,2,4,8,16):
            g=k//ng
            xgroup=u.view(256,ng,g)
            sx=xgroup.abs().amax(-1,keepdim=True).div(127.).clamp(min=1e-12)
            codes=(xgroup/sx).round().clamp(-127,127)
            y=(codes*sx).reshape(256,k)@z.T*c.T.float()
            fit=err(y,slice(0,128));valid=err(y,slice(128,None))
            print(json.dumps(dict(**base,g=g,ng=ng,fit8=fit,eval8=valid)),file=f,flush=True)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    with open('results/groupfit.jsonl','x')as f:
        for (i,name),sel in adaptive.policy().items():
            if sel is None:
                fit(i,name,f)
                print(i,name,flush=True)
