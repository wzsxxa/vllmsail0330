"""Skip unused token embeddings and final projections on intermediate pipeline stages.
Restricted to the verified untied BF16 text architecture and the unmodified stage interfaces.
"""
from pathlib import Path
import json,os,hashlib,inspect,torch
from vllm.v1.worker.gpu_worker import Worker
from vllm.distributed import get_pp_group
from vllm.model_executor.models.utils import PPMissingLayer
class Unused(PPMissingLayer):
    def forward(self,*args,**kwargs):
        raise RuntimeError('this projection cannot be executed by a non-owning stage')
class Lean(Worker):
    @torch.inference_mode()
    def load_model(self,**kwargs):
        from vllm.model_executor.models import qwen3_moe as mod
        pg=get_pp_group();v=self.vllm_config;cfg=v.model_config.hf_text_config
        start=pg.is_first_rank;end=pg.is_last_rank
        current=inspect.getsource(mod)
        checked=(not cfg.tie_word_embeddings and not v.speculative_config and not v.quant_config and
           not getattr(v,'lora_config',None)and not v.model_config.supports_multimodal_inputs and
           cfg.model_type=='qwen3_moe' and cfg.architectures==['Qwen3MoeForCausalLM']and
           v.parallel_config.tensor_parallel_size==1 and v.parallel_config.pipeline_parallel_size>=2 and
           v.model_config.dtype==torch.bfloat16 and
           'self.embed_tokens = VocabParallelEmbedding(' in current and
           'self.lm_head = ParallelLMHead(' in current and
           'if not get_pp_group().is_last_rank:' in current and 'if get_pp_group().is_first_rank:' in current)
        if not checked:raise ValueError('unverified pipeline model or task')
        record=dict(rank=self.rank,first=start,last=end,model_type=cfg.model_type,source=hashlib.sha256(current.encode()).hexdigest(),
                     skipped=[],parameters={},size=[int(cfg.vocab_size),int(cfg.hidden_size)])
        save=Path(os.environ['PROJ3_DATA'])/f'moe_stage_{self.rank}.json'
        backup=(mod.VocabParallelEmbedding,mod.ParallelLMHead)
        def skip(key):
            def unused(count,width,*a,**k):
                if [count,width]!=record['size'] or key in record['skipped']:
                    raise RuntimeError('unexpected projection layout')
                record['skipped'].append(key)
                return Unused()
            return unused
        try:
            if not start:mod.VocabParallelEmbedding=skip('embedding')
            if not end:mod.ParallelLMHead=skip('head')
            result=super().load_model(**kwargs)
        finally:
            mod.VocabParallelEmbedding,mod.ParallelLMHead=backup
        model=self.get_model()
        for name,w in model.named_parameters():
            if 'embed_tokens'in name or 'lm_head'in name:record['parameters'][name]=list(w.shape)
        record['layers']=[model.model.start_layer,model.model.end_layer]
        save.write_text(json.dumps(record,indent=2))
        assert len(record['skipped'])==2-int(start)-int(end)
        assert any('embed_tokens'in k for k in record['parameters'])==start
        assert any('lm_head'in k for k in record['parameters'])==end
        return result
