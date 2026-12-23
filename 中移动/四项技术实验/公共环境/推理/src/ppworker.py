"""Remove the unused input embedding from non-first stages of an untied text-only pipeline.
Worker-local construction override, restored even if the loader raises.
"""
import inspect,json,os,torch,hashlib
from pathlib import Path
from vllm.v1.worker.gpu_worker import Worker
from vllm.distributed import get_pp_group
class Lean(Worker):
    @torch.inference_mode()
    def load_model(self,**kw):
        from vllm.model_executor.models import qwen3_5 as mod
        v=self.vllm_config;cfg=v.model_config.hf_text_config
        fn=mod.Qwen3_5Model
        origin=fn.__init__
        text=inspect.getsource(fn)
        conditional=not get_pp_group().is_first_rank and not cfg.tie_word_embeddings and v.speculative_config is None
        conditional=conditional and not getattr(v,'lora_config',None) and cfg.model_type=='qwen3_5_text'
        conditional=conditional and 'self.embed_tokens = VocabParallelEmbedding(' in text and not v.model_config.supports_multimodal_inputs
        ev=dict(rank=self.rank,enabled=conditional,first=get_pp_group().is_first_rank,tied=cfg.tie_word_embeddings,
                model_type=cfg.model_type,has_lora=bool(getattr(v,'lora_config',None)),spec=v.speculative_config is not None,supports_mm=v.model_config.supports_multimodal_inputs,embed_class='self.embed_tokens = VocabParallelEmbedding(' in text,mm=getattr(v.model_config,'is_multimodal_model',None),
                constructor=hashlib.sha256(text.encode()).hexdigest(),skipped=0)
        def lighter(obj,*a,**k):
            embed=mod.VocabParallelEmbedding
            def skip(size,width,*args,**kwargs):
                if (size,width)==(cfg.vocab_size,cfg.hidden_size):
                    ev['skipped']+=1
                    return mod.PPMissingLayer()
                return embed(size,width,*args,**kwargs)
            mod.VocabParallelEmbedding=skip
            try:return origin(obj,*a,**k)
            finally:mod.VocabParallelEmbedding=embed
        if conditional:fn.__init__=lighter
        try:result=super().load_model(**kw)
        finally:fn.__init__=origin
        ev['weights']={n:list(p.shape)for n,p in self.get_model().named_parameters()if 'embed_tokens'in n or'lm_head'in n}
        Path(os.environ['PROJ3_DATA'],f'pp_{self.rank}.json').write_text(json.dumps(ev,indent=1))
        return result
