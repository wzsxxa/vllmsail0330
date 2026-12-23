"""Persist only calibration statistics from the four synthetic inputs, no model weights."""
from pathlib import Path
import os,hashlib,json,torch,functools
from safetensors import safe_open
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1]/'results'
MODEL=Path(os.environ['MODEL'])
FILE=ROOT/'calibration.safetensors'
def digest(f):
    with f.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def ident():
    return {k:digest(MODEL/k)for k in ('config.json','model.safetensors.index.json')}
@functools.cache
def table():
    with safe_open(FILE,framework='pt',device='cpu')as f:
        if f.metadata()!=ident() or digest(FILE)!=(ROOT/'calibration.sha256').read_text().split()[0]:
            raise ValueError('Unmatched calibration metadata or file checksum')
        return {n:f.get_tensor(n) for n in f.keys()}
def lookup(i,name,kind):
    return table()[f'{i}.{name}.{kind}'].cuda().float()
def create():
    import aware4,smooth
    raw=Path(os.environ['Z'])/'raw'
    policy=aware4.select();t={}
    for (i,name),a in sorted(policy.items()):
        prefix=f'{i}.{name}.'
        values=[torch.load(raw/f'{j}-{i}-{name}.cal',weights_only=True) for j in range(4)]
        t[prefix+'max']=torch.stack([v['amax']for v in values]).amax(0).contiguous()
        x=torch.cat([v['test']for v in values]).cuda().float()
        d=x.abs().mean(0).clamp(min=1.e-4).pow(a)
        t[prefix+'scale']=d.cpu()
        t[prefix+'weight']=(x/d).square().mean(0).clamp(min=1.e-10).contiguous().cpu()
    assert len(t)==768 and not FILE.exists()
    save_file(t,str(FILE),metadata=ident())
    (ROOT/'calibration.sha256').write_text(digest(FILE)+'  '+FILE.name+'\n')
    assert all(torch.equal(t[k],table()[k])for k in t)
    print(len(t),FILE.stat().st_size,flush=True)
if __name__=='__main__':create()
