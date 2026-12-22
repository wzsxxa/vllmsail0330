"""Literal FWHT, a one-program version, and a conventional orthogonal matrix."""
from kv_eval import had,rel,root
import torch,json,statistics as st,triton
import triton.language as tl
from lowbit import timing
@triton.jit
def _one(X,S,Y):
    i=tl.program_id(0)
    d=tl.arange(0,256)
    a=tl.load(X+i*256+d).to(tl.float32)*tl.load(S+d)
    for j in tl.static_range(0,8):
        m=1<<j
        other=tl.gather(a,d^m,axis=0)
        a=other+tl.where((d&m)==0,a,-a)
    tl.store(Y+i*256+d,a*(1./16.))
def fused(x,s):
    y=torch.empty_like(x)
    _one[(x.shape[0],)](x,s,y,num_warps=1)
    return y
def staged(x,s):
    z=x*s
    for i in range(8):
        a,b=z.view(-1,2,2**i).unbind(1)
        z=torch.stack([a+b,a-b],dim=1)
    return z.reshape(-1,256)/16
if __name__=='__main__':
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_tf32=False
    r=had(seed=1222);h=had();s=(r[:,0]*16).contiguous()
    with open('results/rotcost.jsonl','x') as f:
        for m in [4,24,512,8192,16384]:
            x=torch.load(root/'4-47-a.pt',weights_only=True)[1].cuda().float().reshape(-1,256)[:m].contiguous()
            ref=x@r
            for name,call in [('mm',lambda:x@r),('staged',lambda:staged(x,s)),('fused',lambda:fused(x,s))]:
                y=call();error=float(rel(ref,y));assert error<2e-5
                t=timing(call,loops=50)
                print(m,name,round(st.median(t),2),flush=True)
                print(json.dumps(dict(n=m,name=name,rel=error,us=st.median(t),times=t)),file=f,flush=True)
    with open('results/rotcheck.jsonl','x') as f:
        for j in range(4,8):
            for i in range(3,64,4):
                q,k,v=[z.cuda().float() for z in torch.load(root/f'{j}-{i}-a.pt',weights_only=True)]
                a=q[-1].reshape(4,6,256);b=k.transpose(0,1)
                def out(x,y):
                    return ((x@y.transpose(-1,-2))/16).softmax(-1)@v.transpose(0,1)
                y0=out(a,b)
                for name,qo,ko,inv in [('plain',h,h,h),('ok',r,r,r.T),('seed',r,had(seed=421),r.T),('missing',None,r,r.T),('transpose',r,r,r)]:
                    key=(b@ko)@inv
                    y=out(a if qo is None else a@qo,b@ko)
                    print(json.dumps(dict(i=i,j=j,mode=name,att=float(rel(y0,y)),k=float(rel(b,key)),replay=float(rel(y0,out(a,key))))),file=f,flush=True)
