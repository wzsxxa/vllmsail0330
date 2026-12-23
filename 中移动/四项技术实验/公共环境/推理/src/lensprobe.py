"""One diagnostic instance only: observe the tensors fed to the first TQ attention.
The storage is copied during graph replay; CPU reads in execute_model are deliberately synchronous.
Do not use this worker for timing.
"""
import torch,os,json
from pathlib import Path
from worker import LabWorker
class Inspect(LabWorker):
    def init_device(self):
        v=super().init_device()
        import vllm.v1.attention.backends.turboquant_attn as mod
        self.log=Path(os.environ['PROJ3_DATA'],'lens.jsonl')
        self.seq=0
        self.active_layer=None
        self.probe=buf=torch.full((24,),-1,dtype=torch.int32,device='cuda')
        self.keep=False
        old=mod.TurboQuantAttentionImpl.forward
        oldvar=mod.triton_turboquant_decode_attention
        oldff=mod.TurboQuantAttentionImpl._flash_attn_varlen
        def track(obj,layer,query,key,value,kv_cache,attn_metadata,*a,**k):
            meta=attn_metadata
            if meta is not None and obj.num_heads==24:
                if self.active_layer is None:self.active_layer=obj
                if self.active_layer is obj and meta.max_query_len<=8:
                    self.keep=True
                    buf[0].fill_(meta.max_query_len)
                    buf[1].fill_(meta.max_seq_len)
                    buf[2].fill_(meta.num_actual_tokens)
                    buf[3].fill_(int(meta.is_prefill))
                    buf[4].fill_(meta.num_decodes)
                    buf[5:6].copy_(meta.seq_lens[:1]);buf[6:8].copy_(meta.query_start_loc[:2])
                    if meta.seq_lens_cpu is not None:buf[8].fill_(int(meta.seq_lens_cpu[0]))
                    buf[9].fill_(int(torch.cuda.is_current_stream_capturing()))
                    buf[10].fill_(0)
                    try:return old(obj,layer,query,key,value,kv_cache,meta,*a,**k)
                    finally:self.keep=False
            return old(obj,layer,query,key,value,kv_cache,meta,*a,**k)
        def var(*a,**kw):
            if self.keep and 'seq_lens'in kw:
                buf[10].fill_(1)
                q=kw['seq_lens']
                cnt=min(len(q),8)
                buf[11:11+cnt].copy_(q[:cnt])
            return oldvar(*a,**kw)
        def ff(self_,*a,**kw):
            if self.keep:buf[10].fill_(2)
            return oldff(self_,*a,**kw)
        mod.TurboQuantAttentionImpl.forward=track
        mod.triton_turboquant_decode_attention=var
        mod.TurboQuantAttentionImpl._flash_attn_varlen=ff
        return v
    def execute_model(self,scheduler_output,*a,**kw):
        self.probe.fill_(-1)
        if scheduler_output.scheduled_new_reqs:self.seq+=1
        ret=super().execute_model(scheduler_output,*a,**kw)
        z=self.probe.tolist()
        if z[0]>0:
            v=dict(serial=self.seq,qmax=z[0],smax=z[1],n=z[2],is_prefill=z[3],dec=z[4],live=z[5],begin=z[6],end=z[7],cpu=z[8],capture=z[9],branch=z[10],synthetic=z[11:19])
            with self.log.open('a')as f:print(json.dumps(v),file=f)
        return ret
