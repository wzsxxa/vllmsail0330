"""Check actual serving branch for grouped INT8 with held-out vLLM activations."""
import torch,json,os
from smooth import w,calibrate,parts,scale
from cal_table import lookup
import groupmm,lowbit
torch.backends.cuda.matmul.allow_tf32=False
def test(i,name,alpha,ng,f):
    s0,x=calibrate(i,name,True)
    w0=torch.cat([w(i,part) for part in parts(i)[name]]).float()
    x=x[128:].contiguous().bfloat16();n,k=w0.shape
    ref=x.float()@w0.T
    a=lookup(i,name,'max')
    assert torch.equal(s0,a)
    d=scale(a,w0,alpha)
    z,s=lowbit.encode(w0*d,8,k)
    inv=d.reciprocal()
    def rel(pred,orig):return float((pred.float()-orig).norm()/orig.norm())
    for m in (1,8,65,1023,1024,1025,4608):
        inp=x.repeat((m+len(x)-1)//len(x),1)[:m]
        y=groupmm.dispatch(inp,z,s,inv,ng)
        selection=(torch.arange(min(m,len(x)),device='cuda')+max(0,m-128))
        xs=inp[selection]
        if m<1024:
            expect=(xs.float()*inv).bfloat16().float()@lowbit.decoded(z,s).float().T
        else:expect=groupmm.check(xs,z,s,inv,ng).float()
        actual=y[selection].float()
        delta=rel(actual,expect)
        assert torch.isfinite(y).all() and delta<.012,(i,name,m,delta)
        print(json.dumps(dict(i=i,name=name,m=m,ng=ng,alpha=alpha,checked=len(xs),delta=delta,loss=rel(actual,ref[selection%128]))),file=f,flush=True)
if __name__=='__main__':
    with open('results/groupcheck.jsonl','x') as f:
        for (i,name),(alpha,ng)in groupmm.policy().items():
            test(i,name,alpha,ng,f)
            print(i,name,ng,flush=True)
