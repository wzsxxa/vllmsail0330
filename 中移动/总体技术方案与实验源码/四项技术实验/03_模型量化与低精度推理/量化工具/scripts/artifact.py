"""Export/reload checks for one real attention block; the service path converts in memory."""
import torch,json,hashlib,os,sys,math
from pathlib import Path
from weight_scan import w,x
from lowbit import encode,decoded
from safetensors.torch import save_file,safe_open

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inspect(path,entry):
    if digest(path)!=entry['sha256']:raise ValueError("content")
    with safe_open(path,framework='pt',device='cpu') as f:
        md=f.metadata()
        for key in ('g','b','n','k','name','version','layout'):
            if md.get(key)!=str(entry[key]):raise ValueError(key)
        z=f.get_tensor('code');s=f.get_tensor('scale')
    n,k,b,g=(entry[key] for key in ('n','k','b','g'))
    if z.shape!=(n if b==8 else n//2,k) or s.shape!=(n,k//g):raise ValueError('shape')
    if not (s.isfinite().all() and s.min()>0):raise ValueError('scale')
    return z.cuda(),s.cuda()

def export(path,kind,key,b,g):
    a=w(3,kind);n,k=a.shape
    z,s=encode(a,b,g)
    entry=dict(n=n,k=k,b=b,g=g,name=kind,version=1,layout='half-row-pair-offset8' if b==4 else 'row-int8')
    save_file({'code':z.cpu(),'scale':s.cpu()},path,metadata={k:str(v) for k,v in entry.items()})
    entry.update(sha256=digest(path),file=path.stat().st_size,payload=z.nbytes+s.nbytes)
    z2,s2=inspect(path,entry)
    assert torch.equal(z,z2) and torch.equal(s,s2)
    inp=x(3,5,key);ref=inp@decoded(z,s).float().T
    test=inp@decoded(z2,s2).float().T
    entry['max_diff']=(ref-test).abs().max().item();assert not entry['max_diff']
    # Reject incompatible manifests before dispatch.
    entry['negative']=[]
    for field,val in [('version',0),('g',g*2),('name','other'),('sha256','0'*64)]:
        try:inspect(path,dict(entry,**{field:val}))
        except ValueError as err:entry['negative'].append(str(err))
        else:raise AssertionError(field)
    return entry
def corners():
    levels=torch.arange(-7,8,dtype=torch.int8,device='cuda')
    a=levels[:,None];b=levels[None,:];v=(a+8).byte()|((b+8).byte()<<4)
    assert ((v&15).to(torch.int8)-8==a).all() and ((v>>4).to(torch.int8)-8==b).all()
    results=[]
    for bits in (4,8):
        for val in (0,1.e-9,-1.e-7,1.e-5,-.125,.25):
            src=torch.full((2,64),val,dtype=torch.bfloat16,device='cuda')
            z,s=encode(src,bits,64);rec=decoded(z,s)
            assert rec.isfinite().all()
            results.append([bits,val,s.min().item(),rec[0,0].item()])
    return dict(pairs=v.numel(),cases=results)
if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32=False
    d=Path(os.environ["Z"])/'roundtrip';d.mkdir(exist_ok=True)
    records=[]
    for name,key in [('self_attn.q_proj','q'),('self_attn.k_proj','q'),('self_attn.v_proj','q'),('mlp.down_proj','d'),('mlp.gate_proj','g'),('mlp.up_proj','g')]:
        for b in [8,4]:
            records.append(export(d/f'{name}-{b}.safetensors',name,key,b,(17408 if key=='d' else 5120) if b==8 else 64))
    Path('results/reload.json').write_text(json.dumps(dict(records=records,**corners()),indent=2))
