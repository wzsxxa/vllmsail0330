"""Inspect actual sharded PPU weights once before any timing. Does not change the forward path."""
import torch,json,os,re,hashlib
from pathlib import Path
from vllm.v1.worker.gpu_worker import Worker
from vllm.distributed import get_tensor_model_parallel_rank as myrank
from vllm.distributed import get_tensor_model_parallel_world_size as peers
class Layout(Worker):
    @torch.inference_mode()
    def load_model(self,**kw):
        result=super().load_model(**kw)
        rec=[]
        for name,module in self.get_model().named_modules():
            if not hasattr(module,'weight')or not isinstance(module.weight,torch.Tensor):continue
            if not name.endswith(('qkv_proj','o_proj','in_proj_qkvz','in_proj_ba','gate_up_proj','down_proj','out_proj','embed_tokens','lm_head')):continue
            x=module.weight.detach()
            row=dict(name=name,shape=list(x.shape),dtype=str(x.dtype))
            if name.endswith('.self_attn.qkv_proj') and x.ndim==2:
                # Extract each partition independently, including duplicate KV heads at TP=8.
                u=12288//peers();v=1024//min(peers(),4)
                row['range']=[u,v,v]
                if x.shape[0]==u+2*v:
                    row['digests']=[hashlib.sha256(z.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()for z in x.split([u,v,v],0)]
            rec.append(row)
        Path(os.environ['PROJ3_DATA'],f'layout_{self.rank}.json').write_text(json.dumps(dict(worker=self.rank,tp=peers(),rank=myrank(),rows=rec),indent=1))
        return result
