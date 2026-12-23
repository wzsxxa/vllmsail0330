"""Worker-scoped BF16 projection fusion after TP/PP sharding.
Validate every shape and write a per-rank execution plan before enabling the path.
"""
import inspect,textwrap,os,json,time,math,hashlib
from pathlib import Path
import torch
from vllm.v1.worker.gpu_worker import Worker

def install(cls):
    fn=cls.forward_cuda
    source=textwrap.dedent(inspect.getsource(fn))
    ref='''    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)'''
    edit='''    if hasattr(self, "pair_weight"):
        joined = torch.nn.functional.linear(hidden_states, self.pair_weight)
        mixed_qkvz = joined[:, :self.left_cols].contiguous()
        ba = joined[:, self.left_cols:self.used_cols].contiguous()
    else:
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)'''
    if source.count(ref)!=1:raise RuntimeError('worker layout changed; use native dispatcher')
    frame=fn.__globals__.copy()
    exec(compile(source.replace(ref,edit),'<local_projection_dispatch>','exec'),frame)
    cls.forward_cuda=frame['forward_cuda']
    return hashlib.sha256(source.encode()).hexdigest()

@torch.inference_mode()
def plan(model,cls,align):
    ans=[]
    for name,module in model.named_modules():
        if not isinstance(module,cls):continue
        a,b=module.in_proj_qkvz,module.in_proj_ba
        if (getattr(a,'bias',None)is not None or getattr(b,'bias',None)is not None or not hasattr(a,'weight')or not hasattr(b,'weight')
            or a.weight.ndim!=2 or b.weight.ndim!=2 or a.weight.shape[1]!=b.weight.shape[1]
            or a.weight.dtype!=torch.bfloat16 or b.weight.dtype!=torch.bfloat16
            or getattr(a,'gather_output',False)or getattr(b,'gather_output',False)):
            ans.append(dict(name=name,status='native'));continue
        u,v=a.weight.shape[0],b.weight.shape[0];k=a.weight.shape[1];n=math.ceil((u+v)/align)*align
        packed=a.weight.new_empty(n,k)
        packed[:u].copy_(a.weight);packed[u:u+v].copy_(b.weight)
        if n>u+v:packed[u+v:].zero_()
        a.weight.data=packed[:u];b.weight.data=packed[u:u+v]
        module.register_buffer('pair_weight',packed,persistent=False)
        module.left_cols=u;module.used_cols=u+v
        ans.append(dict(name=name,status='pair',tp=module.tp_size,left=u,right=v,in_features=k,padded=n,aliases=a.weight.data_ptr()==packed.data_ptr()and b.weight.data_ptr()==packed[u:].data_ptr()))
    return ans

class Fused(Worker):
    def init_device(self):
        val=super().init_device()
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as cls
        self.layer=cls;self.hash=install(cls)
        return val
    @torch.inference_mode()
    def load_model(self,**kw):
        val=super().load_model(**kw)
        torch.cuda.synchronize();start=time.perf_counter()
        align=int(os.getenv('PROJ3_FUSE','128'));assert align in [1,32,64,128,256]
        rows=plan(self.get_model(),self.layer,align)
        torch.cuda.synchronize()
        obj=dict(source=self.hash,align=align,sec=time.perf_counter()-start,rank=self.rank,records=rows)
        Path(os.environ['PROJ3_DATA'],f'pair_{self.rank}.json').write_text(json.dumps(obj,indent=1))
        print('pair pack',self.rank,len(rows),obj['sec'],flush=True)
        return val
