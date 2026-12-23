"""Fit one diagonal scale on four calibration traces. Evaluate on disjoint traces."""
from pathlib import Path
import os,json,torch
from weight_scan import w,R
from lowbit import encode
def parts(i):
    m={'mlp.gate_up_proj':['mlp.gate_proj','mlp.up_proj'],'mlp.down_proj':['mlp.down_proj']}
    if i%4==3:m.update({'self_attn.qkv_proj':['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'],'self_attn.o_proj':['self_attn.o_proj']})
    else:m.update({'linear_attn.in_proj_qkvz':['linear_attn.in_proj_qkv','linear_attn.in_proj_z'],'linear_attn.out_proj':['linear_attn.out_proj']})
    return m

def calibrate(i,name,full=False):
    values=[torch.load(R/f'{j}-{i}-{name}.cal',weights_only=True) for j in range(8 if full else 4)]
    p=torch.stack([v['amax'] for v in values[:4]]).amax(0).cuda().float()
    if full:return p,torch.cat([v['test'] for v in values]).cuda().float()
    return p

def scale(a,w,alpha):
    if alpha==0:return torch.ones_like(a)
    # Bound the transform on zero and near-zero channels.
    x=a.clamp(min=1e-5).pow(alpha)/w.abs().amax(0).clamp(min=1e-5).pow(1-alpha)
    return (x/x.median().clamp(min=1e-6)).clamp(1./64,64)

def test(i,kind,names,f):
    a,x=calibrate(i,kind,True);wt=torch.cat([w(i,n) for n in names]).float()
    ref=x@wt.T
    for alpha in (0,.25,.4,.5,.6,.75):
        s=scale(a,wt,alpha)
        z,c=encode(wt*s,8,wt.shape[1])
        q=x/s
        m=q.abs().amax(1,keepdim=True).clamp(min=1.e-8)/127
        yi=(q/m).round().clamp(-127,127)@z.float().T
        y=yi*m*c.T.float()
        y16=q@z.float().T*c.T.float()
        entry=dict(i=i,name=kind,alpha=alpha)
        for key,l,r in [('fit',0,128),('eval',128,256)]:
            for bits,res in [(8,y),(16,y16)]:
                entry[key+str(bits)]=((res[l:r]-ref[l:r]).norm()/ref[l:r].norm()).item()
        print(json.dumps(entry),file=f,flush=True)
if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32=False
    with open('results/smooth.jsonl','x') as f:
        for i in range(64):
            for name,names in parts(i).items():test(i,name,names,f)
            print(i,flush=True)
