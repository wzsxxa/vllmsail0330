"""Index and header admission checks, not a performance test or model execution.
The Range reader aborts when a server attempts to stream an entire large checkpoint shard.
"""
from pathlib import Path
import sys,json,os,requests,struct,hashlib,time,collections,math,concurrent.futures as cf,gzip,threading
import checkpoint as ck
names={'dense235':'Qwen/Qwen3-235B-A22B','experts671':'deepseek-ai/DeepSeek-V3','experts1000':'moonshotai/Kimi-K2-Instruct','experts355':'ZhipuAI/GLM-4.5'}
root=Path('models');dst=Path('raw/inventory');local=threading.local()
def sha(x):return hashlib.sha256(x).hexdigest()
def read(model,meta,n=0):
    if not hasattr(local,'s'):local.s=requests.Session()
    end=min(n or meta['Size'],meta['Size'])
    assert end<100_000_000
    key=meta['Path']
    for rep in range(8):
        try:
            url=f'https://www.modelscope.cn/models/{model}/resolve/master/{key}'
            if rep>1:url+='?probe='+str(n)+'x'+str(rep)
            opts={'Range':f'bytes=0-{end-1}','Accept-Encoding':'identity'}
            with local.s.get(url,headers=opts,timeout=(15,45),stream=True)as r:
                if r.status_code==206:assert r.headers['Content-Range']==f"bytes 0-{end-1}/{meta['Size']}"
                else:assert r.status_code==200 and end==meta['Size'],r.status_code
                b=r.content
                assert len(b)==end
                if not n:assert sha(b)==meta['Sha256']
                return b
        except Exception as ex:
            if rep in (0,5):print(model,key,rep,repr(ex)[:110],flush=True)
            if rep==7:raise
            time.sleep(1+rep)
def run(code):
    model=names[code];base='https://www.modelscope.cn/'
    p=root/(model.split('/')[-1]+'.meta')
    if not p.exists():
        res=requests.get(base+'api/v1/models/'+model+'/repo/files?Revision=master&Recursive=true',timeout=45)
        res.raise_for_status();p.write_bytes(res.content)
    store=root/(code+'_heads');store.mkdir(exist_ok=True)
    inv={row['Path']:row for row in json.loads(p.read_bytes())['Data']['Files']if '/' not in row['Path']and row['Type']!='tree'}
    def get(k):
        p=store/k
        if not p.exists():p.write_bytes(read(model,inv[k]))
        b=p.read_bytes()
        assert sha(b)==inv[k]['Sha256']
        return ck.parse(b)
    cfg=get('config.json');info=get('model.safetensors.index.json');where=info['weight_map']
    files=sorted(set(where.values()))
    def download(k):
        meta=inv[k];p=store/(k+'.head')
        if not p.exists():
            b=read(model,meta,131072)
            n=struct.unpack('<Q',b[:8])[0];assert 0<n<99000000
            if len(b)<8+n:b=read(model,meta,n+8)
            assert len(b)>=8+n
            ck.parse(b[8:8+n]);p.write_bytes(b[:n+8])
        return len(p.read_bytes())
    with cf.ThreadPoolExecutor(8)as pool:
        for i,L in enumerate(pool.map(download,files)):
            if i%20==0:print(code,i,len(files),L,flush=True)
    seen=set();dims=collections.Counter();cat=collections.Counter();counts=collections.Counter();layers=collections.Counter();params=collections.Counter();parts=[]
    t=time.perf_counter()
    ck.size.update(F8_E4M3FN=1,F8_E5M2=1,F8_E8M0=1)
    for k in files:
        b=(store/(k+'.head')).read_bytes();h=ck.parse(b[8:]);h.pop('__metadata__',None)
        assert len(b)==8+struct.unpack('<Q',b[:8])[0]
        total=inv[k]['Size'];pos=0
        for name,x in sorted(h.items(),key=lambda v:v[1]['data_offsets']):
            assert name not in seen;seen.add(name)
            pos=ck.verify(name,x,pos,total-len(b),k,where)
            u=math.prod(x['shape']);size=x['data_offsets'][1]-x['data_offsets'][0]
            dims[x['dtype']]+=size;counts[x['dtype']]+=1;params[x['dtype']]+=u
            a,i=ck.region(name);cat[a]+=size
            if a=='decoder':layers[i]+=size
        assert pos+len(b)==total
        parts.append(dict(file=k,pos=pos,head=len(b),n=len(h),header_hash=sha(b),remote_digest=inv[k]['Sha256'],revision=inv[k]['Revision']))
    assert set(where)==seen
    size=sum(dims.values())
    nc=cfg.get('text_config',cfg).get('num_hidden_layers',0)
    assert set(range(nc))<=set(layers)
    rec=dict(code=code,model=model,local_ms=1000*(time.perf_counter()-t),index_hash=inv['model.safetensors.index.json']['Sha256'],config_hash=inv['config.json']['Sha256'],metadata=info.get('metadata'),files=len(parts),bytes=size,head=sum(y['head']for y in parts),tensors=len(seen),depth=nc,cat=cat,dtypes=dims,count=counts,values=params,layers=layers,shards=parts)
    (dst/f'{code}.json').write_text(json.dumps(rec,indent=1))
    print(code,'verified',dict(list(rec.items())[6:15]),flush=True)
if __name__=='__main__':
    errors=[]
    for code in sys.argv[1:]or names.keys():
        try:run(code)
        except Exception as e:
            import traceback
            traceback.print_exc();errors.append(code)
    if errors:raise RuntimeError(errors)
