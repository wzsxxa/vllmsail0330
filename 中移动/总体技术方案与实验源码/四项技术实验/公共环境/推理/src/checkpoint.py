"""Read local safetensors headers before allocation. Check payload continuity, index and layer plan."""
import os,re,json,struct,sys,hashlib,time,statistics as st,math
from pathlib import Path
from collections import Counter,defaultdict
size={'BF16':2,'F16':2,'F32':4,'F64':8,'I8':1,'U8':1,'I32':4,'I64':8,'F8_E4M3':1,'F8_E4M3FN':1,'F8_E8M0':1,'F8_E5M2':1,'BOOL':1,'U16':2,'I16':2,'U32':4,'U64':8}
class CheckError(Exception):pass
def require(x,key):
    if not x:raise CheckError(key)
def unique(pairs):
    v={}
    for k,x in pairs:
        require(k not in v,'duplicate_key');v[k]=x
    return v
def parse(b):
    return json.loads(b,object_pairs_hook=unique)
def region(name):
    if name.startswith('mtp.'):return 'mtp',None
    if name.startswith(('model.visual.','vision_tower.','visual.','model.vision_tower.','multi_modal_projector.','model.multi_modal_projector.')):return 'vision',None
    m=re.search(r'\.layers\.(\d+)\.',name)
    if m:return 'decoder',int(m[1])
    if 'embed_tokens' in name:return 'embedding',None
    if 'lm_head' in name:return 'output',None
    return 'other',None
def verify(key,v,pos,end,filename,where):
    require(key in where and filename==where[key],'index_entry')
    require(v['dtype'] in size and all(isinstance(s,int)and s>=0 for s in v['shape']),'type_shape')
    a,b=v['data_offsets'];length=math.prod(v['shape'])*size[v['dtype']]
    require(a==pos,'gap_or_overlap')
    require(b-a==length,'byte_length')
    require(0<=a<=b<=end,'truncated')
    return b
def size_mode(dims,total):
    physical=sum(dims.values())
    if total is None:return 'no_declared_size'
    if total==physical:return 'physical'
    logical=2*sum(v//size[k]for k,v in dims.items())
    if total==logical//2:return 'elements'
    if any(k.startswith('F8_')for k in dims)and total==logical:return 'logical_bf16'
    raise CheckError('total')

def scan(d,remote_sizes=None,strict_fields=False):
    d=Path(d);index=d/'model.safetensors.index.json'
    cfg=parse((d/'config.json').read_bytes())
    if index.is_file():
        inv=parse(index.read_bytes());where=inv['weight_map'];blocks=sorted(set(where.values()))
    else:
        blocks=['model.safetensors'];where=None;inv={}
    recipe=[];details=[];seen=set()
    tc=cfg.get('text_config',cfg);depth=tc.get('num_hidden_layers')
    extra=0 if strict_fields else int(tc.get('num_nextn_predict_layers')or 0)
    local_name=lambda file:d/(file+('.head' if remote_sizes is not None else ''))
    for f in blocks:
        require(f==Path(f).name and f.endswith('.safetensors'),'bad_shard_name')
        require(local_name(f).is_file(),'absent_shard')
    for file in blocks:
        require(file==Path(file).name and file.endswith('.safetensors'),'bad_shard_name')
        path=local_name(file);require(path.is_file(),'absent_shard')
        total=path.stat().st_size if remote_sizes is None else remote_sizes[file]
        with path.open('rb')as src:
            h=src.read(8);require(len(h)==8,'short_header')
            n=struct.unpack('<Q',h)[0];require(n<=min(100_000_000,total-8),'header_bound')
            buf=src.read(n);tensor=parse(buf);tensor.pop('__metadata__',None)
        if where is None:where={k:file for k in tensor}
        pos=0
        for k,v in sorted(tensor.items(),key=lambda p:p[1]['data_offsets']):
            require(k not in seen,'duplicate_tensor');seen.add(k)
            end=verify(k,v,pos,total-8-n,file,where)
            cat,ix=region(k)
            if extra and depth and cat=='decoder'and depth<=ix<depth+extra:cat='nextn'
            recipe.append(dict(name=k,file=file,offset=pos+8+n,n=end-pos,dtype=v['dtype'],shape=v['shape'],category=cat,layer=ix))
            pos=end
        require(pos+n+8==total,'tail')
        details.append(dict(name=file,total=total,header=n+8,tensors=len(tensor),digest=hashlib.sha256(buf).hexdigest()))
    require(set(where)==seen,'missing_tensor')
    if extra and depth:require(set(x['layer']for x in recipe if x['category']=='nextn')==set(range(depth,depth+extra)),'nextn')
    if depth:require(set(x['layer']for x in recipe if x['category']=='decoder')==set(range(depth)),'layers')
    payload=sum(x['n']for x in recipe)
    if 'total_size'in inv.get('metadata',{}):
        dims=Counter()
        for x in recipe:dims[x['dtype']]+=x['n']
        flag=size_mode(dims,inv['metadata']['total_size'])
        if strict_fields:require(flag=='physical','total')
    return recipe,details,tc
def classify(x):
    n=x['name']
    if x['category']=='vision':return 'skip'
    if 'out_proj.weight'in n or 'o_proj.weight'in n or 'down_proj.weight'in n:return 'input'
    if x['category']in ['embedding','output']:return 'output'
    if any(y in n for y in ['q_proj.','k_proj.','v_proj.','up_proj.','gate_proj.','in_proj_','conv1d.weight','.dt_bias','.A_log']):return 'output'
    return 'replica'
def assign(rec,tp,pp,depth,mtp=False):
    """Byte plan for balanced TP 1/2/4 and PP. Counts logical local payloads, no alignment or allocator."""
    rows=[]
    for stage in range(pp):
        for rank in range(tp):
            manifest=[]
            for x in rec:
                mode=classify(x);cat=x['category']
                if mode=='skip'or(cat in ('mtp','nextn')and not mtp):continue
                location=(x['layer']*pp//depth if cat=='decoder' else 0 if cat=='embedding' else pp-1)
                if stage!=location:continue
                if mode!='replica':require(x['shape'][int(mode=='input')]%tp==0,'nondivisible')
                manifest.append(dict(**x,mode=mode,owned=x['n']//(1 if mode=='replica' else tp)))
            modes=sorted(set(x['mode']for x in manifest))
            rows.append(dict(tp=tp,pp=pp,stage=stage,rank=rank,files=len(set(x['file']for x in manifest)),tensors=len(manifest),
                min_layer=min(x['layer']for x in manifest if x['layer']is not None),max_layer=max(x['layer']for x in manifest if x['layer']is not None),
                logical=sum(x['owned']for x in manifest),source=sum(x['n']for x in manifest),
                breakdown={k:sum(x['owned']for x in manifest if x['mode']==k)for k in modes}))
    return rows
def summary(code):
    d=Path(os.getenv(code,code));folder=Path('raw/inventory');name=d.name if '/'in code else code.lower()
    latency=[]
    for _ in range(12):
        start=time.perf_counter_ns();rec,s,tc=scan(d);latency.append((time.perf_counter_ns()-start)/1e6)
    counts=Counter();vol=Counter();layers=Counter();nparams=0
    for x in rec:
        counts[x['category']]+=1;vol[x['category']]+=x['n'];nparams+=math.prod(x['shape'])
        if x['category']=='decoder':layers[x['layer']]+=x['n']
    schedules=[]
    if code in ['HYBRID','DENSE']:
        for tp,pp in [(1,1),(2,1),(4,1),(1,2),(2,2),(1,4)]:
            schedules+=assign(rec,tp,pp,len(layers))
    with (folder/f'{name}_tensors.jsonl').open('w')as f:
        for row in rec:print(json.dumps(row,separators=(',',':')),file=f)
    info=dict(tensors=len(rec),volume=vol,count=counts,perlayer=layers,total_values=nparams,shards=s,parse_ms=latency,plans=schedules,
              layer_types=tc.get('layer_types',[]),fields={k:tc[k]for k in ('model_type','hidden_size','intermediate_size','num_hidden_layers','vocab_size','num_attention_heads','num_key_value_heads','head_dim','full_attention_interval','max_position_embeddings') if k in tc})
    (folder/f'{name}.json').write_text(json.dumps(info,indent=1))
    print(code,len(rec),sum(vol.values()),len(s),dict(vol),round(st.median(latency[1:]),3))
if __name__=='__main__':
    for code in sys.argv[1:]:summary(code)
