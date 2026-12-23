"""Fit capacity-constrained placement on calibration requests, validate on held-out dispatches.
Repack real expert weights and gate rows under a bijective per-layer permutation.
"""
from pathlib import Path
import hashlib,json,math,os,collections,re,sys,time
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from checkpoint import scan
root=Path('raw/dex7')
out=Path('raw/mapping');out.mkdir(exist_ok=True)
def assignment(cost,slots):
    n=64
    assert len(cost)==n and n%slots==0
    loads=np.zeros(slots,dtype=float);count=np.zeros(slots,dtype=int)
    own=np.full(n,-1,dtype=int)
    for expert in sorted(range(n),key=lambda i:(-cost[i],i)):
        target=min([s for s in range(slots)if count[s]<n//slots],key=lambda s:(loads[s],count[s],s))
        loads[target]+=cost[expert]
        count[target]+=1
        own[expert]=target
    assert np.all(count==n//slots)
    return own
def profile():
    train=[];test=[];labels=[]
    for row in map(json.loads,(root/'routing.jsonl').read_text().splitlines()):
        a=np.load(root/(row['key']+'.npz'),allow_pickle=False)['routes']
        assert a.shape==(640,26,6)and hashlib.sha256(a.tobytes()).hexdigest()==row['record']
        counts=lambda v:np.array([np.bincount(v[:,k,:].flatten(),minlength=64)for k in range(26)])
        c=np.stack([counts(a[:512]),counts(a[512:])])
        if row['phase']=='calibration':train.append(c)
        else:test.append(c);labels.append(row['key'])
    tr=np.array(train);te=np.array(test)
    assert tr.shape==te.shape==(30,2,26,64)
    weights=(tr/tr.sum(-1,keepdims=True)).mean(0).mean(0)
    np.savez_compressed(out/'frequencies.npz',train=tr,test=te,weights=weights)
    with (out/'balance.jsonl').open('w',buffering=1)as f:
        for slots in (2,4,8):
            candidates={'linear':np.tile(np.arange(64)//(64//slots),(26,1)),
                'cyclic':np.tile(np.arange(64)%slots,(26,1)),
                'greedy':np.array([assignment(layer,slots)for layer in weights])}
            for mode,owner in candidates.items():
                table=(np.arange(slots)[None,None,:]==owner[:,:,None]).astype(int)
                assert np.all(table.sum(1)==64//slots)
                perm=owner.argsort(axis=-1,kind='stable').argsort(axis=-1,kind='stable')
                assert np.all(perm//(64//slots)==owner)
                words={str(k+1):perm[k].tolist()for k in range(26)}
                if mode=='greedy':(out/f'permutation{slots}.json').write_text(json.dumps(words))
                for split,src in [('cal',tr),('test',te)]:
                    x=np.einsum('aple,led->apld',src,table)
                    assert np.all(x.sum(-1)==src.sum(-1))
                    for j,phase in enumerate(('prefill','decode')):
                        y=x[:,j,:,:]
                        over=y.max(-1)/y.mean(-1)-1
                        for i in range(30):
                            z=dict(mode=mode,phase=phase,slots=slots,split=split,request=i,counts=y[i].tolist(),
                                   key=labels[i]if split=='test'else None,avg=float(over[i].mean()),maximum=float(over[i].max()))
                            print(json.dumps(z,separators=(',',':')),file=f)
                        print(slots,mode,split,phase,round(over.mean()*100,3),round(np.quantile(over,.95)*100,3),flush=True)
def pack(select=False):
    start=time.perf_counter();torch.set_num_threads(3)
    src=Path('models/ds16');dest=Path('models/ds16_select' if select else 'models/ds16_perm');dest.mkdir(exist_ok=True)
    mapping=json.loads((out/'permutation2.json').read_text())
    if select:
        record=json.loads((out/'select.jsonl').read_text().splitlines()[0]);assert record['slots']==2
        for k in mapping:
            if int(k)not in record['enabled']:mapping[k]=list(range(64))
        (out/'selected2.json').write_text(json.dumps(mapping))
    assert sorted(map(int,mapping))==list(range(1,27))
    perm={k:torch.tensor(v)for k,v in mapping.items()}
    meta=json.loads((src/'model.safetensors.index.json').read_text())
    files=meta['weight_map'];new={};summaries=[];gates=0;experts=0
    for f in src.iterdir():
        if f.name.endswith(('.safetensors','.index.json')):continue
        if f.is_file()and not(dest/f.name).exists():(dest/f.name).symlink_to(f.resolve())
    for f in sorted(set(files.values())):
        with safe_open(src/f,framework='pt')as sf:
            table={};keys={}
            for k in sf.keys():
                v=sf.get_tensor(k)
                z=re.fullmatch(r'model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)',k)
                g=re.fullmatch(r'model\.layers\.(\d+)\.mlp\.gate\.weight',k)
                name=k
                if z:
                    name='model.layers.'+z[1]+'.mlp.experts.'+str(perm[z[1]][int(z[2])].item())+'.'+z[3]
                    experts+=1
                if g:
                    assert tuple(v.shape)==(64,2048)
                    v=v[torch.argsort(perm[g[1]])].contiguous()
                    gates+=1
                assert name not in new and files[k]==f
                table[name]=v;new[name]=f;keys[name]=k
            path=dest/f
            if not path.exists():save_file(table,str(path),metadata={'format':'pt'})
            with safe_open(path,framework='pt')as after:
                assert set(table)==set(after.keys())
                for name,orig in keys.items():
                    v=after.get_tensor(name)
                    m=re.fullmatch(r'model\.layers\.(\d+)\.mlp\.gate\.weight',orig)
                    if m:v=v[perm[m[1]]]
                    u=sf.get_tensor(orig)
                    assert v.dtype==u.dtype and torch.equal(v.view(torch.uint8),u.view(torch.uint8)),orig
            with path.open('rb')as data:summaries.append(dict(name=f,n=len(table),sha256=hashlib.file_digest(data,'sha256').hexdigest()))
            print(f,summaries[-1]['n'],flush=True)
    assert set(new)==set(files)and gates==26 and experts==26*64*3
    meta['weight_map']=new;(dest/'model.safetensors.index.json').write_text(json.dumps(meta,indent=1))
    recipe,parts,cfg=scan(dest);assert len(recipe)==len(files)
    record=dict(gates=gates,expert_tensors=experts,total=len(recipe),details=summaries,seconds=time.perf_counter()-start)
    (out/('selectedok.json'if select else 'verified.json')).write_text(json.dumps(record,indent=1));print('verified',record['total'],flush=True)
if __name__=='__main__':profile();pack()
