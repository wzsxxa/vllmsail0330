"""Process-local vLLM extensions. No installed package is edited."""
import os,torch,re,json
from pathlib import Path
from vllm.v1.worker.gpu_worker import Worker

def hooks(model):
    # Save real attention inputs after normalization and positional encoding.
    # Only the isolated eager run is instrumented. No HTTP performance data from this run.
    raw=Path(os.environ["Z"])/'raw'; switches=raw/'switch'
    def hook(i,key):
        def save(m,args):
            if not switches.exists() or args[0].shape[0]<256:return
            idx,num=map(int,switches.read_text().split())
            path=raw/f'{idx}-{i}-{key}.pt'
            if path.exists():return
            if key=='a':
                q,k,v=[x[:num].reshape(num,-1,256) for x in args[:3]]
                assert q.shape[1]==24 and k.shape[1]==v.shape[1]==4
                data=[x.contiguous().cpu().clone() for x in (q,k,v)]
            else:
                x=args[0][:num]
                data=x[::num//64].contiguous().cpu().clone()
            torch.save(data,path)
        return save
    rec={}
    for name,m in model.named_modules():
        match=re.search(r'layers\.(\d+)\.(.*)$',name)
        if not match:continue
        i=int(match[1]); name=match[2]
        key={'self_attn.attn':'a','self_attn.qkv_proj':'q','mlp.gate_up_proj':'g','mlp.down_proj':'d'}.get(name)
        if key:
            rec[key]=rec.get(key,0)+1
            m.register_forward_pre_hook(hook(i,key))
    print("Capture set",rec,flush=True)
    assert rec=={'a':16,'q':16,'g':64,'d':64}

class LabWorker(Worker):
    def init_device(self):
        val=super().init_device()
        if os.getenv("WQ"):
            import weights
            weights.install()
        if os.getenv("RHT"):
            import kpatch
            kpatch.install()
            if os.getenv("FASTKV"):kpatch.paired()
            if os.getenv("PROTECT") in ("route","padded"):kpatch.route()
        return val

    @torch.inference_mode()
    def load_model(self,**kwargs):
        val=super().load_model(**kwargs)
        if os.getenv("PROTECT"):
            marks={n:[m.kv_cache_dtype,m.attn_backend.get_name()] for n,m in self.get_model().named_modules() if n.endswith(".self_attn.attn")}
            (Path(os.environ["OUTDIR"]) / "active.json").write_text(json.dumps(marks,indent=2))
        if os.getenv("CAP")=="cal":
            import calib
            calib.start(self.get_model())
        elif os.getenv("CAP"):hooks(self.get_model())
        if os.getenv("WQ"):
            import weights
            weights.convert(self.get_model())
        return val

    def initialize_from_config(self,kv_cache_config):
        if os.getenv('PROBE'):
            cfg=kv_cache_config
            groups=[]
            for g in cfg.kv_cache_groups:
                spec=g.kv_cache_spec
                p=spec.page_size_bytes
                used=spec.max_memory_usage_bytes(self.vllm_config)
                groups.append(dict(name=g.layer_names[0],count=len(g.layer_names),kind=type(spec).__name__,page=p,block=spec.block_size,need=used,quota=(used+p-1)//p))
            raw=cfg.kv_cache_tensors
            res=dict(blocks=cfg.num_blocks,layout=str(cfg.kv_cache_layout),length=self.vllm_config.model_config.max_model_len,groups=groups,tensors=[dict(name=t.layers[0],n=len(t.layers),size=t.size,stride=t.block_stride,layer_stride=t.layer_stride)for t in raw])
            (Path(os.environ['OUTDIR'])/'allocation.json').write_text(json.dumps(res,indent=1))
        return super().initialize_from_config(kv_cache_config)
