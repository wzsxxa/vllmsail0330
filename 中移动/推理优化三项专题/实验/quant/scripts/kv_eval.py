"""Replay independent queries from 16 layers with a causal mask, matched FP32 reference."""
import torch,os,json,math,importlib.util
from pathlib import Path
root=Path(os.environ['Z'])/'raw'
def had(d=256,seed=0):
    h=torch.ones((1,1))
    while len(h)<d:
        h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
    if seed:
        sign=torch.randint(0,2,(d,),generator=torch.Generator(device='cpu').manual_seed(seed),device="cpu").float()*2-1
        h=h*sign.to(h.device)[:,None]
    return (h/math.sqrt(d)).cuda()
def book(d=256):
    import importlib.metadata as im
    path=im.distribution('vllm').locate_file("vllm/model_executor/layers/quantization/turboquant/centroids.py")
    spec=importlib.util.spec_from_file_location('centroids',str(path))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.get_centroids(d,4).float().cuda()
def u(a,b=4,g=64,asym=False):
    v=a.reshape(-1,g);l=(1<<b)-1
    if asym:
        lo=v.amin(-1,keepdim=True)
        s=((v.amax(-1,keepdim=True)-lo)/l).clamp(min=1e-8)
        out=((v-lo)/s+.5).floor().clamp(0,l)*s.half().float()+lo.half().float()
    else:
        s=(v.abs().amax(-1,keepdim=True)/(l//2)).clamp(min=1.e-7).half().float()
        out=(v/s).round().clamp(-(l//2),l//2)*s
    return out.view_as(a)
def lm(a,cent,nc=True):
    m=a.norm(dim=-1,keepdim=True)
    idx=torch.bucketize(a/(m+1.e-8),(cent[:-1]+cent[1:])*.5)
    t=cent[idx]
    if nc:t=t/t.norm(dim=-1,keepdim=True).clamp(min=1.e-12)
    return t*m.half().float()
def rel(a,b):
    return (a-b).norm()/a.norm().clamp(min=1.e-10)
def compare(i,j,h,r,c):
    q,k,v=[t.cuda().float() for t in torch.load(root/f"{j}-{i}-a.pt",weights_only=True)]
    n=len(k);pick=torch.linspace(n//2,n-1,32,device="cuda").long()
    # Fold six consecutive query heads into each KV group, preserving query order.
    query=q[pick].reshape(32,4,6,256).transpose(0,1).reshape(4,-1,256)
    mask=torch.arange(n,device="cuda")[None,None,:]>pick.repeat_interleave(6)[None,:,None]
    def att(a,b):
        l=(query@a.permute(1,2,0))*.0625
        logp=torch.log_softmax(l.masked_fill(mask,-1.e8),-1)
        p=logp.exp()
        return l,logp,p,p@b.transpose(0,1)
    l0,lp0,p0,y0=att(k,v)
    ix0=p0.topk(8).indices
    for name,t in [('raw',None),('had',h),('rht',r),('r2',had(seed=421)),('r3',had(seed=1618))]:
        a=k if t is None else k@t
        ratio=a.abs().amax(-1)/a.square().mean(-1).sqrt().clamp(min=1.e-10)
        item=dict(layer=i,id=j,n=n,tr=name,mean_ratio=ratio.mean().item(),max_ratio=ratio.max().item(),vabs=v.abs().amax().item(),
                  kabs=k.abs().amax().item(),krms=k.square().mean().sqrt().item(),vrms=v.square().mean().sqrt().item())
        def result(label,ak,b):
            kk=ak if t is None else ak@t.T
            l,lp,p,y=att(kk,b)
            yrel=(y-y0).norm(dim=-1)/y0.norm(dim=-1).clamp(min=1.e-10)
            top8=(p.topk(8).indices[...,None]==ix0[...,None,:]).any(-1).float().mean()
            m=k.norm(dim=-1)
            values=dict(kl=(p0*(lp0-lp)).sum(-1).mean(),top8=top8,top1=(p.argmax(-1)==p0.argmax(-1)).float().mean(),
              lrel=rel(l0,l),orel=rel(y0,y),krel=rel(k,kk),vrel=rel(v,b),cos=torch.nn.functional.cosine_similarity(y0,y,dim=-1).mean(),
              nratio=(kk.norm(dim=-1)/(m+1e-9)).mean(),p95=torch.quantile(yrel.flatten(),.95),mse=(kk-k).square().mean())
            d={z:f.item() for z,f in values.items()}
            assert all(math.isfinite(num) for num in d.values()),(item,label,d)
            print(json.dumps(dict(item,mode=label,**d)),file=output,flush=True)
        if name in ['r2','r3']:
            result('lmnc',lm(a,c),v)
            continue
        result('fp',a,v)
        result('u4',u(a),v)
        result('lm',lm(a,c,False),v)
        result('lmnc',lm(a,c),v)
        if name=='raw':
            for b,d in [(8,8),(8,4),(4,8),(4,4)]:
                result(f'k{b}v{d}',u(k,b),u(v,d))
            for g in [32,64,128,256]:
                result(f'v{g}',k,u(v,4,g,True))
            result('v4sym',k,u(v))
            result('v8sym',k,u(v,8))
            result('k8',u(k,8),v)
        else:
            result('all',lm(a,c),u(v,4,256,True))
            result('nonc',lm(a,c,False),u(v,4,256,True))
            result('all64',lm(a,c),u(v,4,64,True))
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    h=had();r=had(seed=1222);c=book()
    Path('results/codebook.json').write_text(json.dumps(c.tolist()))
    with open('results/kv.jsonl','x') as output:
        for i in range(3,64,4):
            for j in range(8):compare(i,j,h,r,c)
            print("layer",i,flush=True)
