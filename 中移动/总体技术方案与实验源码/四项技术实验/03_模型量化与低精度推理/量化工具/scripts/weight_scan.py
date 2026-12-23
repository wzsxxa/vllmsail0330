"""Layer and grouping ablation on real service activations and BF16 weights."""
from pathlib import Path
import os,torch,json,math
from safetensors import safe_open
import lowbit
M=Path(os.environ["MODEL"])
idx=json.loads((M/"model.safetensors.index.json").read_text())['weight_map']
R=Path(os.environ["Z"])/"raw"
def w(i,kind):
    name=f'model.language_model.layers.{i}.{kind}.weight'
    with safe_open(M/idx[name],framework="pt",device='cpu') as f:
        return f.get_tensor(name).cuda()
def x(i,j,which):
    return torch.load(R/f'{j}-{i}-{which}.pt',weights_only=True).cuda().float()
def norms(t):
    return t.square().mean().sqrt()
def assess(i,key,kind,f):
    a=w(i,kind).float()
    n,k=a.shape
    xx=torch.cat([x(i,j,key) for j in range(8)])
    ref=xx@a.T;rx=xx[256:]; ry=ref[256:]
    wrel=a.norm();rr=ry.norm()
    xmax=xx.abs().amax(0);rms=xx.square().mean(-1).sqrt()
    v=dict(i=i,kind=kind,n=n,k=k,wrms=norms(a).item(),wmax=a.abs().max().item(),aratio=(xx.abs().amax(-1)/rms.clamp(min=1e-12)).mean().item(),peak=(xmax.max()/norms(xx)).item(),wr=(a.abs().amax(-1)/a.square().mean(-1).sqrt().clamp(min=1e-12)).mean().item())
    cal=xx[:256]
    # Same reduction order for all bit widths. Group rescaling tested separately from clipping.
    for b,g,clip,alpha in [(8,k,1,0),(8,64,1,0),(4,0,1,0),(4,k,1,0),(4,128,1,0),(4,64,1,0),(4,32,1,0),(4,64,.90,0),(4,64,1,.5)]:
        scale=cal.abs().mean(0).clamp(min=1e-4).pow(alpha)
        wf=a*scale
        if g==0:
            s=(wf.abs().amax()/7).clamp(min=1e-7).half().float()
            recon=(wf/s).round().clamp(-7,7)*s
        elif clip<1:
            v0=wf.reshape(n,-1,g)
            s=(v0.abs().amax(-1,keepdim=True)*clip/7).clamp(min=1e-7).half().float()
            recon=((v0/s).round().clamp(-7,7)*s).flatten(1)
        else:
            q,s=lowbit.encode(wf,b,g);recon=lowbit.decoded(q,s).float()
        recon=recon/scale
        if clip<1 or g==0:recon=recon.bfloat16().float()
        y=rx@recon.T
        rec=dict(**v,b=b,g=g,clip=clip,alpha=alpha,wl2=((a-recon).norm()/wrel).item(),
              yl2=((ry-y).norm()/rr).item(),cos=torch.nn.functional.cosine_similarity(ry.flatten(),y.flatten(),dim=0).item(),
              top=(ry.argmax(-1)==y.argmax(-1)).float().mean().item(),bytes=n*k*b//8+2*(n*k//g if g else 1))
        assert math.isfinite(rec["yl2"])
        print(json.dumps(rec),file=f,flush=True)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    with open("results/weight.jsonl","x") as f:
        for i in range(64):
            if i%4==3:
                for k in ['k','v','q']:assess(i,'q','self_attn.'+k+'_proj',f)
            for k,kind in [('g','mlp.gate_proj'),('g','mlp.up_proj'),('d','mlp.down_proj')]:
                assess(i,k,kind,f)
            print("layer",i,flush=True)
