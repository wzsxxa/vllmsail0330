"""Create or verify an engine-specific rank-local checkpoint for a fixed TP size.
A deployment archive is complete only after all ranks and all checksums are present.
"""
from pathlib import Path
import sys,os,hashlib,json,shutil,re,time,math
root=Path(os.environ.get('HYBRID','models/base'))
folder=Path(os.environ.get('RANKBASE','models/state2'))
sha=lambda f:hashlib.file_digest(f,'sha256').hexdigest()
def digest(p):
    with p.open('rb')as f:return sha(f)
def start():
    folder.mkdir(parents=True,exist_ok=False)
    for p in root.iterdir():
        if p.is_file()and p.suffix in ('.json','.txt','.jinja')and not any(w in p.name for w in ('index.json','crc32')):shutil.copyfile(p,folder/p.name)
def check(n):
    from safetensors import safe_open
    config=digest(root/'config.json');begin=time.perf_counter()
    assert config==digest(folder/'config.json')
    info=[]
    for i in range(n):
        files=sorted(folder.glob(f'model-rank-{i}-part-*.safetensors'))
        assert sorted(int(re.findall(r'part-(\d+)',str(f))[-1])for f in files)==list(range(len(files))) and files
        seen=set()
        for p in files:
            with safe_open(p,framework='pt')as sf:
                keys=set(sf.keys());assert not(keys&seen)and keys
                seen.update(keys)
            info.append(dict(file=p.name,rank=i,bytes=p.stat().st_size,keys=len(keys),sha256=digest(p)))
        assert any(k.endswith('embed_tokens.weight')for k in seen)and any(k.endswith('lm_head.weight')for k in seen)
    manifest=dict(tp=n,pp=1,format='sharded_state',config=config,files=info,seconds=time.perf_counter()-begin)
    (folder/'rank_manifest.txt').write_text(json.dumps(manifest,indent=1))
    Path('raw/split/state'+str(n)+'.json').write_text(json.dumps(manifest,indent=1))
    print('validated',len(info),manifest['seconds'])
if __name__=='__main__':
    if sys.argv[1]=='init':start()
    else:check(int(sys.argv[1]))
else:
    import torch
    from vllm.model_executor.model_loader.sharded_state_loader import ShardedStateLoader
    from vllm.v1.worker.gpu_worker import Worker
    class Store(Worker):
        @torch.inference_mode()
        def load_model(self,**kw):
            result=super().load_model(**kw)
            torch.cuda.synchronize();a=time.perf_counter()
            ShardedStateLoader.save_model(self.get_model(),str(folder),max_size=2*1024**3)
            torch.cuda.synchronize()
            obj=dict(rank=self.rank,sec=time.perf_counter()-a)
            Path(os.environ['PROJ3_DATA'],f'export_{self.rank}.json').write_text(json.dumps(obj,indent=1))
            return result
